"""Write the 51 scale changes into existing GGUF quantization blocks and LoRA rows."""

import hashlib
from pathlib import Path

import dense_write_scale as fit
from binding_portable import checksum
from width_study import read

t = fit.t
DONE = fit.ROOT / "saved.json"


def paths(mode):
    if mode not in fit.MODES:
        raise ValueError("Invalid edit")
    return tuple(fit.ROOT / (mode + suffix) for suffix in (".gguf", ".lora.gguf"))


def config():
    source = t.pack.checked(fit.SOURCE)
    return {
        "code": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "model": source["model"],
        "adapter": source["adapter"],
        "bytes": source["bytes"],
    }


def index(name):
    items = name.split(".")
    if (
        len(items) not in (4, 5)
        or items[0] != "blk"
        or items[3] != "weight"
        or items[2] not in ("attn_output", "ffn_down")
    ):
        return None
    if len(items) == 5 and items[4] != "lora_b":
        return None
    layer = int(items[1])
    if layer not in range(26):
        raise ValueError("Invalid layer")
    slot = 2 * layer + int(items[2] == "ffn_down")
    return slot - 1 if slot else None


def update(raw, kind, ratio, keep):
    import numpy as np

    if not 0.75 <= ratio <= 1.25:
        raise ValueError("Unsafe scale")
    data = raw.copy()
    if kind == 1 and raw.dtype == "<f2":
        values = data
    elif kind in (11, 12) and raw.dtype == "uint8":
        size = 110 if kind == 11 else 144
        blocks = data.reshape(len(data), -1, size)
        values = (blocks[:, :, -2:] if kind == 11 else blocks[:, :, :4]).view("<f2")
    else:
        raise ValueError("Unexpected type")
    next_values = (values[keep].astype(float) * ratio).astype("<f2")
    if not np.isfinite(next_values).all():
        raise ValueError("Bad scale result")
    values[keep] = next_values
    return data


def save(gg, src, dest, is_adapter, v, expected):
    import numpy as np

    if src == dest or len(v) != 51:
        raise ValueError("Invalid target")
    reader = gg.GGUFReader(str(src))
    worst = 0.0
    touched = set()
    keep = fit.g.shared()
    tmp = dest.with_suffix(".pending")
    h = hashlib.sha256()
    old = hashlib.sha256()
    with src.open("rb") as f, tmp.open("wb") as out:

        def unchanged(n):
            if n < 0:
                raise ValueError("Overlapping writes")
            while n:
                chunk = f.read(min(n, 1 << 20))
                if not chunk:
                    raise ValueError("Truncated weight file")
                n -= len(chunk)
                old.update(chunk)
                h.update(chunk)
                out.write(chunk)

        for tensor in sorted(reader.tensors, key=lambda q: q.data_offset):
            i = index(tensor.name)
            if i is None:
                continue
            if i in touched:
                raise ValueError("Duplicate output")
            touched.add(i)
            kind = int(tensor.tensor_type)
            actual = 1 if is_adapter else 11 if i % 2 == 0 else 12
            n = 4 if is_adapter else 8448 if i % 2 == 0 else 4096
            if (
                kind != actual
                or tuple(tensor.shape[:2]) != (n, 2816)
                or (is_adapter and i % 2)
            ):
                raise ValueError("Invalid scale target")
            unchanged(int(tensor.data_offset) - f.tell())
            raw = tensor.data.reshape(2816, -1)
            source = f.read(raw.nbytes)
            if source != raw.tobytes():
                raise ValueError("Misaligned tensor")
            old.update(source)
            result = update(raw, kind, 1 + v[i], keep)
            if not np.array_equal(result[1024:1280], raw[1024:1280]):
                raise ValueError("Mixed group was altered")
            if not is_adapter:
                rows = np.array([0, 1023, 1280, 2815])
                a, b = (
                    gg.dequantize(z[rows], tensor.tensor_type).astype(float)
                    for z in (raw, result)
                )
                worst = max(
                    worst, float(np.linalg.norm(b - a * (1 + v[i])) / np.linalg.norm(a))
                )
                # Q4_K stores a product and a separately rounded subtraction.
                # Verify every FP16 coefficient at its actual storage precision.
                word_count = 55 if kind == 11 else 72
                fields = [54] if kind == 11 else [0, 1]
                for field in fields:
                    before = raw.view("<f2")[:, field::word_count]
                    after = result.view("<f2")[:, field::word_count]
                    expected_scales = (before[keep].astype("d") * (1 + v[i])).astype(
                        "<f2"
                    )
                    if not np.array_equal(after[keep], expected_scales):
                        raise ValueError("Bad stored field")
                span = 110 if kind == 11 else 144
                codes = slice(None, -2) if kind == 11 else slice(4, None)
                if not np.array_equal(
                    result.reshape(-1, span)[:, codes], raw.reshape(-1, span)[:, codes]
                ):
                    raise ValueError("Changed low-bit codes")
            elif not np.array_equal(
                result[keep], (raw[keep].astype("d") * (1 + v[i])).astype("<f2")
            ):
                raise ValueError("Changed adapter precision")
            h.update(result)
            out.write(result)
        unchanged(src.stat().st_size - f.tell())
    if (
        len(touched) != (16 if is_adapter else 51)
        or old.hexdigest() != expected
        or h.hexdigest() != checksum(tmp)
    ):
        raise ValueError("Byte verification failed")
    print(dest.name, "maximum sampled relative rounding error", worst, flush=True)
    tmp.replace(dest)
    return h.hexdigest()


def checked(file=DONE, verify=False):
    cfg = config()
    data = t.c.load(file, cfg)
    if (
        set(data) != set(fit.MODES)
        or len({h for pair in data.values() for h in pair}) != 6
    ):
        raise ValueError("Missing scale controls")
    for m, values in data.items():
        if (
            sum(p.stat().st_size for p in paths(m)) != cfg["bytes"]
            or len(values) != 2
            or not all(len(s) == 64 for s in values)
        ):
            raise ValueError("Changed weight file")
        if verify and values != [checksum(p) for p in paths(m)]:
            raise ValueError("Changed storage")
    return data


def run():
    import bit_tensors

    if DONE.exists():
        return checked(verify=True)
    gg = bit_tensors.library()
    cfg = config()
    results = {}
    estimates = fit.checked()
    for mode, v in estimates["edits"].items():
        results[mode] = [
            save(gg, src, out, j == 1, v, cfg[role])
            for j, (src, out, role) in enumerate(
                zip(t.paths(fit.SOURCE), paths(mode), ("model", "adapter"), strict=True)
            )
        ]
        print("Verified scales", mode, "bytes", cfg["bytes"], flush=True)
    t.verify(fit.SOURCE)
    t.c.save(DONE, cfg, results, checked)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
