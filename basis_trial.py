"""Re-express one grouped value space and compare one-coordinate interventions."""

import json
from contextlib import contextmanager

from activation_map import OUT, TARGET, families, forward, modules, prepare
from core_fit import layers_of
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import load_engine


def reflector(vector):
    import torch

    unit = vector / vector.norm()
    eye = torch.eye(len(vector), dtype=vector.dtype, device=vector.device)
    if unit[0] < 0:
        unit = -unit
    diff = eye[0] - unit
    if diff.norm() < 1e-7:
        return eye
    diff = diff / diff.norm()
    return eye - 2 * torch.outer(diff, diff)


def rotations(samples):
    import torch

    width = samples.shape[1]
    calc = samples.double()
    gram = calc.T @ calc
    if not gram.trace() > 0:
        raise ValueError("No signal to orient")
    original = int(gram.diagonal().argmax())
    first = torch.linalg.eigh(gram.double()).eigenvectors[:, -1].float()
    rnd = torch.randn(width, generator=torch.Generator().manual_seed(20071)).to(
        first.device
    )
    identity = torch.eye(width, device=first.device)
    return {
        "original": (identity, original),
        "random": (reflector(rnd), 0),
        "aligned": (reflector(first), 0),
    }


@contextmanager
def change_basis(attn, head, n_query, n_value, rotation):
    import torch

    assert n_query % n_value == 0 and attn.v_proj.bias is None
    width = rotation.shape[0]
    group = n_query // n_value
    value_head = head // group
    q0 = value_head * group
    rows = slice(value_head * width, (value_head + 1) * width)
    cols = slice(q0 * width, (q0 + group) * width)
    v = attn.v_proj.weight[rows]
    o = attn.o_proj.weight[:, cols]
    v0, o0 = v.detach().clone(), o.detach().clone()
    try:
        with torch.no_grad():
            v.copy_(rotation.double().T @ v0.double())
            o.copy_(
                (
                    o0.double().reshape(o.shape[0], group, width) @ rotation.double()
                ).flatten(1)
            )
        yield
    finally:
        with torch.no_grad():
            v.copy_(v0)
            o.copy_(o0)
        assert torch.equal(v, v0) and torch.equal(o, o0)


def capture(engine, module, batches, head, width):
    import torch

    interaction = []
    background = []
    baselines = []
    for batch in batches:
        values = []

        def read(mod, inputs, output, values=values):
            values.append(inputs[0][:, :, head * width : (head + 1) * width].float())

        hook = module.register_forward_hook(read)
        try:
            baselines.append(forward(engine, batch))
        finally:
            hook.remove()
        x = values[0].reshape(-1, 6, values[0].shape[1], width)
        pairs = x[:, 1::2] - x[:, ::2]
        diffs = pairs[:, 0] - pairs[:, 1:].mean(1)
        pos = torch.arange(x.shape[2], device=x.device)[None, :]
        valid = (pos >= batch["source"][::6, None]) & (pos <= batch["last"][::6, None])
        interaction.append(diffs[valid])
        background.append(x[:, 0][valid])
    return torch.cat(interaction), torch.cat(background), baselines


def retention(baselines, changed, batches):
    import torch

    result = {"max_drift": 0, "flips": 0, "correct_pairs": 0}
    for (m0, a0, (a, b)), (m1, a1, _), batch in zip(
        baselines, changed, batches, strict=True
    ):
        result["max_drift"] = max(result["max_drift"], (m0 - m1).abs().max().item())
        result["flips"] += (a0 != a1).sum().item()
        truth = batch["signs"][:, None] * m0.new_tensor([1, -1])
        result["correct_pairs"] += (
            (a1[:, :2] == torch.where(truth > 0, a, b)).all(1).sum().item()
        )
    return result


def run(engine):
    import torch

    lock = json.loads((OUT / "heads.json").read_text())
    assert fingerprint(engine.model) == lock["model"]
    key = lock["key"]
    head = lock["selection"]["peak"]
    width = lock["width"]
    module = dict(modules(engine))[key]
    attn = layers_of(engine)[int(key.split(".")[0])].self_attn
    cfg = engine.model.config
    fit = [prepare(engine, families("map"))]
    groups = families("replicate")
    batches = [prepare(engine, groups[i : i + 12]) for i in range(0, len(groups), 12)]
    train, _, _ = capture(engine, module, fit, head, width)
    test, background, base = capture(engine, module, batches, head, width)
    report = {"model": lock["model"], "site": key, "head": head, "rows": {}}
    for label, (rotation, col) in rotations(train).items():
        # The training image enables TensorFloat32. Audit the stored float32 basis with full precision.
        error = (
            (
                rotation.double().T @ rotation.double()
                - torch.eye(width, device=rotation.device, dtype=torch.float64)
            )
            .abs()
            .max()
            .item()
        )
        if not error < 1e-6:
            raise ValueError(f"Rotation failed orthogonality check: {error}")
        row = {"column": col, "orthogonality_error": error}
        for desc, mat in [
            ("map", train),
            ("replicate", test),
            ("background", background),
        ]:
            row[desc] = float(
                ((mat @ rotation[:, col]).square().sum() / mat.square().sum()).item()
            )
        with change_basis(
            attn, head, cfg.num_attention_heads, cfg.num_key_value_heads, rotation
        ):
            rotated = [forward(engine, batch) for batch in batches]
            row["rotation"] = retention(base, rotated, batches)
            weight = module.weight[:, head * width + col]
            saved = weight.clone()
            try:
                weight.zero_()
                edited = [forward(engine, batch) for batch in batches]
                row["cut"] = retention(rotated, edited, batches)
            finally:
                weight.copy_(saved)
        assert fingerprint(engine.model) == lock["model"]
        print("basis", label, row, flush=True)
        report["rows"][label] = row
    write(OUT / "basis.json", report)
    from origin_probe import compare_origins

    scan = json.loads((OUT / "map.json").read_text())
    compare_origins(engine, batches, base, scan["selection"][:2])
    from pair_probe import test_pair

    test_pair(engine, lock)
    assert fingerprint(engine.model) == lock["model"]


if __name__ == "__main__":
    import torch

    with torch.inference_mode():
        run(load_engine(TARGET))
