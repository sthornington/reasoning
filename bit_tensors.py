"""Decode GGUF back into the original model coordinates for causal tests."""

import sys
from pathlib import Path

import bit_calibrate as b
import bit_export as e
from binding_portable import checksum
from precision_patch import dimensions
from width_study import read


def library():
    sys.path[:0] = [
        str(Path(d).resolve()) for d in (".local/llama.cpp/gguf-py", ".local/gguf-deps")
    ]
    import gguf

    return gguf


def native_names():
    keys = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
    }
    for i in range(26):
        base = f"model.layers.{i}."
        for key, (module, projection, _) in b.PROJECTIONS.items():
            keys[f"blk.{i}.{key}.weight"] = base + module + "." + projection + ".weight"
        for key, norm in [
            ("attn_norm", "input_layernorm"),
            ("ffn_norm", "post_attention_layernorm"),
        ]:
            keys[f"blk.{i}.{key}.weight"] = base + norm + ".weight"
    return keys


def restore(x, key):
    if ".attn_q." in key or ".attn_k." in key:
        heads = 32 if ".attn_q." in key else 8
        return x.reshape(heads, 64, 2, x.shape[-1]).transpose(1, 2).reshape_as(x)
    return x


def books():
    import numpy as np

    gguf = library()
    bf = b.FOLDER / "BF16.gguf"
    meta = read(e.DONE)
    if checksum(bf) != meta["aligned"]["bf16"] or meta != {
        k: e.validate(k) for k in e.ARMS
    }:
        raise ValueError("Mismatched parent files")
    readers = {k: gguf.GGUFReader(str(e.path(k))) for k in e.ARMS}
    readers["native"] = gguf.GGUFReader(str(bf))
    data = {k: {t.name: t for t in r.tensors} for k, r in readers.items()}
    names = native_names()
    if any(
        set(data[k]) != set(names) or len(r.tensors) != 236 for k, r in readers.items()
    ):
        raise ValueError("Incomplete tensor inventory")
    for key in names:
        orig = data["native"][key]
        linear = key in b.inventory()
        emb = key == "token_embd.weight"
        if orig.tensor_type.name != ("BF16" if linear or emb else "F32"):
            raise ValueError("Unexpected native dtype")
        for arm in e.ARMS:
            t = data[arm][key]
            expected = meta[arm]["linear"] if linear else "Q4_K" if emb else "F32"
            if t.tensor_type.name != expected or dimensions(orig) != dimensions(t):
                raise ValueError(f"Unexpected encoding or shape {key}")
            if not linear and not np.array_equal(
                t.data.ravel(), (data["aligned"][key] if emb else orig).data.ravel()
            ):
                raise ValueError("Unmatched embedding or normalization")
        if linear and np.array_equal(
            data["shuffled"][key].data, data["aligned"][key].data
        ):
            raise ValueError("No calibration effect on " + key)
    return readers, data


def verify_native(t, weight):
    import torch

    if t.tensor_type.name == "BF16":
        x = torch.from_numpy(t.data.copy()).view(torch.bfloat16)
    else:
        x = torch.from_numpy(t.data.copy()).to(torch.bfloat16)
    if weight.dtype != x.dtype or not torch.equal(restore(x, t.name), weight.cpu()):
        raise ValueError("Native layout mismatch " + t.name)


def decode(t, device):
    import gguf
    import torch

    width, rows, _, _ = dimensions(t)
    x = t.data.reshape(rows, -1)
    out = torch.empty((rows, width), device=device, dtype=torch.bfloat16)
    for i in range(0, rows, 1024):
        values = gguf.dequantize(x[i : i + 1024], t.tensor_type)
        out[i : i + 1024].copy_(torch.from_numpy(values))
    if not torch.isfinite(out).all():
        raise ValueError("Invalid dequantization")
    return restore(out, t.name)
