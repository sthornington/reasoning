"""Replace only one 256-wide slice in each narrowed tensor with the shared projection."""

import math
import sys
from pathlib import Path

import dense_stream_blend as b
import ffn_residual as quant
from binding_portable import checksum
from rule_vote_rank import save_adapter
from width_study import read

p, c = b.p, b.c
ROOT = b.ROOT / "models"


def marker(a):
    if a not in b.ORDER:
        raise ValueError("Unknown export")
    return ROOT / (a + ".json")


def paths(a):
    stem = marker(a)
    return stem.with_suffix(".gguf"), stem.with_suffix(".lora.gguf")


def config(a):
    return {
        "driver": checksum(Path(__file__)),
        "source": checksum(Path(p.__file__)),
        "adapter": checksum(Path("rule_vote_rank.py")),
        "quantize": checksum(Path(quant.__file__)),
        "library": checksum(quant.o.LIB),
        "deployment": read(p.DONE)["digest"],
        "basis": b.checked()[a],
        "mode": a,
    }


def input_gain(t, tensors, mix):
    import numpy as np

    if t.name == "token_embd.weight":
        return np.ones(len(mix))
    prefix, layer, part, _ = t.name.split(".")
    if (
        part not in ("ffn_gate", "ffn_up", "attn_q", "attn_k", "attn_v")
        or prefix != "blk"
    ):
        raise ValueError("Unexpected input type")
    name = f"blk.{layer}." + part.split("_")[0] + "_norm.weight"
    return tensors[name].data.reshape(-1)[mix].astype(float)


def replace(gg, t, tensors, U, scales):
    import numpy as np

    mix, _ = b.indices()
    n, m = map(int, t.shape[:2])
    storage = t.data.reshape(m, -1)
    axis = int(n == p.FULL)
    data = p.keep(storage, axis, b.RIGHT)
    if int(t.tensor_type) == 0:
        if m != 1 or n != p.FULL or not t.name.endswith("norm.weight"):
            raise ValueError("Unexpected floating weights")
        data[0, b.LEFT * b.CUT : (b.LEFT + 1) * b.CUT] = (
            scales if t.name == "output_norm.weight" else 1.0
        )
        return data, None
    kind = int(t.tensor_type)
    if axis:
        gain = input_gain(t, tensors, mix)
        w = gain[:, None] * U
        old = storage.reshape(m, 12, -1)
        dest = data.reshape(m, 11, -1)
        error = energy = 0.0
        for start in range(0, m, 4096):
            r = slice(start, start + 4096)
            mixed = np.ascontiguousarray(
                old[r][:, [b.LEFT, b.RIGHT]].reshape(len(old[r]), -1)
            )
            x = gg.dequantize(mixed, t.tensor_type)
            target = x.astype(float) @ w
            packed = quant.pack(
                np.ascontiguousarray(target, dtype=np.float32), kind=kind
            )
            dest[r, b.LEFT] = packed
            delta = gg.dequantize(packed, t.tensor_type) - target
            error += float(np.sum(delta**2))
            energy += float(np.sum(target**2))
    else:
        if m != p.FULL or t.name.split(".")[-2] not in ("attn_output", "ffn_down"):
            raise ValueError("Unexpected residual write")
        x = gg.dequantize(np.ascontiguousarray(storage[mix]), t.tensor_type)
        target = U.T @ x.astype(float)
        packed = quant.pack(np.ascontiguousarray(target, dtype=np.float32), kind=kind)
        data[b.LEFT * b.CUT : (b.LEFT + 1) * b.CUT] = packed
        delta = gg.dequantize(packed, t.tensor_type) - target
        error = float(np.sum(delta**2))
        energy = float(np.sum(target**2))
    if not (math.isfinite(energy) and 0 <= error < energy):
        raise ValueError(f"Repacking failed {t.name}")
    return data, math.sqrt(error / energy)


def unchanged(before, after, axis):
    import numpy as np

    old = np.moveaxis(before, axis, 0)
    new = np.moveaxis(after, axis, 0)
    if (
        old.dtype != new.dtype
        or old.shape[1:] != new.shape[1:]
        or len(old) % 12
        or len(old) * 11 != len(new) * 12
    ):
        return False
    step = len(old) // 12
    return all(
        old[j * step : (j + 1) * step].tobytes()
        == new[j * step : (j + 1) * step].tobytes()
        for j in range(11)
        if j != b.LEFT
    )


def project_adapter(a, U):
    import numpy as np

    mix, _ = b.indices()
    matrices = {}
    for t in a.tensors:
        if t.name.endswith(".ffn_down.weight.lora_a") and t.data.shape == (4, 8448):
            v = t.data
        elif t.name.endswith(".ffn_down.weight.lora_b") and t.data.shape == (p.FULL, 4):
            v = p.keep(t.data, 0, b.RIGHT)
            v[b.LEFT * b.CUT : (b.LEFT + 1) * b.CUT] = U.T @ t.data[mix].astype(float)
            if not unchanged(t.data, v, 0):
                raise ValueError("Adapter exceeded mixed slice")
        else:
            raise ValueError("Unexpected adapter")
        if not np.isfinite(v).all():
            raise ValueError("Bad projected adapter")
        matrices[t.name] = v
    return matrices


def checked(a, file=None, *, verify=False):
    d = c.load(file or marker(a), config(a))
    if (
        d["parameters"] != p.SMALL
        or d["bytes"] != p.BYTES
        or d["bytes"] != sum(f.stat().st_size for f in paths(a))
        or len(d["errors"]) != 183
        or not all(0 <= v < 1 for v in d["errors"].values())
    ):
        raise ValueError("Changed export size or projections")
    for name, weight in zip(("model", "adapter"), paths(a), strict=True):
        if len(d[name]) != 64 or (verify and checksum(weight) != d[name]):
            raise ValueError("Stored projection changed")
    return d


def prepare(a):
    import hashlib

    import numpy as np

    import bit_tensors

    if marker(a).is_file():
        return checked(a, verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config(a)
    before = c.verify_source()
    gg = bit_tensors.library()
    q, adapter = (gg.GGUFReader(str(f)) for f in p.paths(p.BASE))
    if float(adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8:
        raise ValueError("Adapter scale")
    tensors = {t.name: t for t in q.tensors}
    gain = b.plan.gains(q)[-1][b.indices()[0]].astype(float)
    U, scales = b.read_basis(a, gain)
    model, lora = paths(a)
    pending = model.with_suffix(".pending")
    meta, offsets = p.header(q)
    hashes, errors = {}, {}
    with pending.open("wb") as f:
        f.write(meta)
        for i, t in enumerate(q.tensors):
            x, err = replace(gg, t, tensors, U, scales)
            if err is not None:
                errors[t.name] = err
            x = np.ascontiguousarray(x)
            hashes[t.name] = hashlib.sha256(x).digest()
            quant.write_at(f, offsets, t.name, x)
            if i % 40 == 0:
                print(a, "packed", i + 1, flush=True)
    fresh = gg.GGUFReader(str(pending))
    count = 0
    if int(fresh.fields[p.ARCH].contents()) != p.WIDTH:
        raise ValueError("Wrong width")
    for old, new in zip(q.tensors, fresh.tensors, strict=True):
        expected = tuple(p.WIDTH if z == p.FULL else z for z in old.shape)
        if (
            old.name != new.name
            or old.tensor_type != new.tensor_type
            or tuple(new.shape) != expected
            or hashlib.sha256(new.data).digest() != hashes[old.name]
            or not unchanged(old.data, new.data, -1 - int(old.shape[1] == p.FULL))
        ):
            raise ValueError("Changed extra coordinates " + old.name)
        count += int(new.n_elements)
    matrices = project_adapter(adapter, U)
    save_adapter(gg, lora, matrices, 32)
    count += sum(int(x.size) for x in matrices.values())
    size = pending.stat().st_size + lora.stat().st_size
    if (
        size != p.BYTES
        or count != p.SMALL
        or before != c.verify_source()
        or cfg != config(a)
    ):
        raise ValueError("Changed inputs or budget")
    pending.replace(model)
    packet = {
        "model": checksum(model),
        "adapter": checksum(lora),
        "parameters": count,
        "bytes": size,
        "errors": errors,
    }
    c.save(marker(a), cfg, packet, lambda tmp: checked(a, tmp, verify=True))
    print(
        "Verified deployment",
        a,
        count,
        size,
        "max relative rounding",
        max(errors.values()),
        flush=True,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare(sys.argv[1])
