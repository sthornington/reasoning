"""Read or write a dense text checkpoint with one shared channel order per gated MLP."""

import hashlib
from pathlib import Path

MAGIC = b"MIXED01"
WIDTH = 64
CHUNK = 512
MIXED = (5, 3)
FLAT = (4, 4)


def codes(weight, bits):
    if bits not in (3, 4, 5, 6) or weight.numel() % WIDTH:
        raise ValueError("Invalid group size or precision")
    x = weight.float().reshape(-1, WIDTH)
    top = (1 << (bits - 1)) - 1
    scale = (x.abs().amax(1, keepdim=True) / top).clamp_min(2**-22).half()
    if not scale.isfinite().all():
        raise ValueError("Unrepresentable scale")
    quant = (x / scale.float()).round().clamp_(-top, top).add_(top).byte()
    return scale, quant


def compress(index, bits):
    import torch

    # Eight values per byte in each bit plane. Put low bits first.
    x = index.reshape(-1, 8)
    powers = torch.arange(8, device=index.device, dtype=torch.uint8)
    return torch.stack(
        [(((x >> i) & 1) << powers).sum(1, dtype=torch.uint8) for i in range(bits)]
    )


def restore(packed):
    import torch

    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    out = torch.zeros((packed.shape[1], 8), device=packed.device, dtype=torch.uint8)
    for i, plane in enumerate(packed):
        out |= ((plane[:, None] >> shifts) & 1) << i
    return out.reshape(-1, WIDTH)


def raw(x):
    import torch

    return x.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()


def unpack(stream, n, kind, device):
    import torch

    size = n * kind.itemsize
    data = bytearray(size)
    if stream.readinto(data) != size:
        raise ValueError("Truncated weight data")
    return torch.frombuffer(data, dtype=kind).to(device)


def matrix(handle, weight, bits, save):
    import torch

    if weight.ndim != 2 or weight.shape[1] % WIDTH or weight.dtype != torch.bfloat16:
        raise ValueError("Bad quantization axes")
    for part in weight.split(CHUNK):
        if save:
            scale, index = codes(part, bits)
            packed = compress(index, bits)
            if not torch.equal(restore(packed), index):
                raise ValueError("Bit-plane verification failed")
            handle.write(raw(scale))
            handle.write(raw(packed))
        else:
            total = part.numel()
            scale = unpack(handle, total // WIDTH, torch.float16, part.device)
            packed = unpack(
                handle, total * bits // 8, torch.uint8, part.device
            ).reshape(bits, -1)
            index = restore(packed)
            if (
                not (scale.isfinite() & (scale > 0)).all()
                or index.max() >= (1 << bits) - 1
            ):
                raise ValueError("Invalid code data")
            part.copy_(
                (
                    (index.float() - ((1 << (bits - 1)) - 1))
                    * scale.float().view(-1, 1)
                ).view_as(part)
            )


def tensors(body):
    yield body.embed_tokens.weight, 6
    for block in body.layers:
        yield block.input_layernorm.weight, 16
        yield block.post_attention_layernorm.weight, 16
        for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
            yield getattr(block.self_attn, k).weight, 5
    yield body.norm.weight, 16


def ordered(mlp):
    return [mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight.T]


def transform(body, handle, order=None, bits=None):
    import torch

    save = order is not None
    if save:
        if bits not in (MIXED, FLAT) or len(order) != len(body.layers):
            raise ValueError("Unexpected precision policy")
        handle.write(MAGIC + bytes(bits))
    else:
        if handle.read(len(MAGIC)) != MAGIC:
            raise ValueError("Wrong checkpoint")
        bits = tuple(handle.read(2))
        if bits not in (MIXED, FLAT):
            raise ValueError("Unexpected precision policy")
    n = 0
    for weight, precision in tensors(body):
        if precision == 16:
            if save:
                handle.write(raw(weight))
            else:
                weight.copy_(
                    unpack(handle, weight.numel(), torch.bfloat16, weight.device)
                )
        else:
            matrix(handle, weight, precision, save)
        n += weight.numel()
    for i, block in enumerate(body.layers):
        matrices = ordered(block.mlp)
        size = matrices[0].shape[0]
        if (
            size % 2
            or size >= 32768
            or any(w.shape != matrices[0].shape for w in matrices)
        ):
            raise ValueError("Bad MLP shape")
        device = matrices[0].device
        ids = (
            order[i].to(device)
            if save
            else unpack(handle, size, torch.int16, device).long()
        )
        if ids.dtype != torch.int64 or not torch.equal(
            ids.sort().values, torch.arange(size, device=device)
        ):
            raise ValueError("Unknown channel permutation")
        if save:
            handle.write(raw(ids.short()))
        for weight in matrices:
            n += weight.numel()
            for group, precision in zip(ids.chunk(2), bits, strict=True):
                block_weight = (
                    weight.index_select(0, group)
                    if save
                    else weight.new_empty((len(group), weight.shape[1]))
                )
                matrix(handle, block_weight, precision, save)
                if not save:
                    weight.index_copy_(0, group, block_weight)
    if n != sum(p.numel() for p in body.parameters()) or (not save and handle.read(1)):
        raise ValueError("Checkpoint does not cover exactly the text model")
    return n


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(folder, engine, order, bits):
    import torch

    root = Path(folder)
    model = engine.model
    body = model.model.language_model
    if (
        body.embed_tokens.weight is not model.lm_head.weight
        or not model.config.text_config.tie_word_embeddings
    ):
        raise ValueError("Expected a tied output layer")
    model.config.text_config.save_pretrained(root)
    engine.tok.save_pretrained(root)
    path = root / "text.bin"
    with torch.no_grad(), path.open("xb") as stream:
        n = transform(body, stream, order, bits)
    (root / "text.sha256").write_text(checksum(path))
    return n


def load(folder, device="cuda"):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    root = Path(folder)
    path = root / "text.bin"
    if checksum(path) != (root / "text.sha256").read_text():
        raise ValueError("Damaged weight file")
    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(
        root, local_files_only=True, padding_side="left", fix_mistral_regex=True
    )
    tok.padding_side = "left"
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("Untied output")
    with torch.no_grad(), path.open("rb") as stream:
        transform(model.model, stream)
    return tok, model.eval()
