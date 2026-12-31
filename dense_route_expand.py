"""Expand existing GGUF codes exactly over the six layers following the route change."""

import struct
from pathlib import Path

import dense_route_path as t
from binding_portable import checksum

v = t.v
p = v.p
ROOT = t.ROOT / "expanded"
SCRIPT = Path(__file__)
LAYERS = range(3, 9)
SITES = {
    f"blk.{n}.{kind}.weight"
    for n in LAYERS
    for kind in (
        "attn_k",
        "attn_q",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    )
}


def marker(w):
    v.marker(w, v.OTHER)
    return ROOT / (w + ".json")


def parent(w):
    return v.u.files(w, v.u.RESTORE)[0]


def config(w):
    ref = p.c.load(v.u.DONE, v.u.config())[v.u.key(w, v.u.RESTORE)]
    return {
        "driver": checksum(SCRIPT),
        "input": ref["model"],
        "width": w,
        "matrices": sorted(SITES),
        "labels": v.u.c.d.PIN,
    }


def directory(q, kind):
    header = bytearray(q.data[: q.data_offset])
    cursor = 0
    seen = set()
    for matrix in q.tensors:
        field = matrix.field
        off = field.offset + sum(a.nbytes for a in field.parts[:4])
        if struct.unpack_from("<IQ", header, off) != (
            int(matrix.tensor_type),
            matrix.data_offset - q.data_offset,
        ):
            raise ValueError("Unrecognized directory")
        size = matrix.n_bytes
        if matrix.name in SITES:
            if (
                matrix.tensor_type.name not in ("Q3_K", "Q4_K", "Q6_K")
                or matrix.name in seen
            ):
                raise ValueError("Expected distinct quantized matrices")
            seen.add(matrix.name)
            size = int(matrix.n_elements) * 4
            struct.pack_into("<I", header, off, int(kind))
        if size % q.alignment:
            raise ValueError("Unaligned matrix")
        struct.pack_into("<Q", header, off + 4, cursor)
        cursor += size
    if seen != SITES:
        raise ValueError("Missing matrix")
    return header, len(header) + cursor


def chunks(gg, tensor):
    import numpy as np

    if tensor.name not in SITES:
        yield memoryview(tensor.data).cast("B")
        return
    rows = tensor.data.reshape(-1, tensor.data.shape[-1])
    for start in range(0, len(rows), 256):
        src = rows[start : start + 256]
        x = gg.dequantize(src, tensor.tensor_type)
        if (
            x.dtype != "<f4"
            or x.shape != (len(src), int(tensor.shape[0]))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid decoded block")
        yield memoryview(np.ascontiguousarray(x)).cast("B")


def validate(gg, q, after, header):
    if bytes(after.data[: after.data_offset]) != header:
        raise ValueError("Changed header")
    for a, b in zip(q.tensors, after.tensors, strict=True):
        kind = gg.GGMLQuantizationType.F32 if a.name in SITES else a.tensor_type
        if (
            a.name != b.name
            or tuple(a.shape) != tuple(b.shape)
            or b.tensor_type != kind
        ):
            raise ValueError("Unexpected matrix after reload")
        pos = 0
        raw = memoryview(b.data).cast("B")
        for block in chunks(gg, a):
            end = pos + len(block)
            if block != raw[pos:end]:
                raise ValueError("Matrix changed")
            pos = end
        if pos != len(raw):
            raise ValueError("Incomplete comparison")


def checked(w, file=None, verify=False):
    dest = marker(w)
    cfg = config(w)
    data = p.c.load(file or dest, cfg)
    path = dest.with_suffix(".gguf")
    if (
        data["bytes"] != path.stat().st_size
        or data["bytes"] <= parent(w).stat().st_size
        or data["sha256"] == cfg["input"]
        or len(data["sha256"]) != 64
        or verify
        and (checksum(path) != data["sha256"] or checksum(parent(w)) != cfg["input"])
    ):
        raise ValueError("Different decoded file")
    return data


def expand(w):
    import bit_tensors

    dest = marker(w)
    if dest.exists():
        return checked(w, verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(w)
    if checksum(parent(w)) != cfg["input"]:
        raise ValueError("Changed base")
    gg = bit_tensors.library()
    q = gg.GGUFReader(str(parent(w)))
    header, size = directory(q, gg.GGMLQuantizationType.F32)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as out:
        out.write(header)
        for a in q.tensors:
            for x in chunks(gg, a):
                out.write(x)
        if out.tell() != size:
            raise ValueError("Changed file length")
    print("Expanded", w, size, flush=True)
    validate(gg, q, gg.GGUFReader(str(tmp)), header)
    data = {"bytes": size, "sha256": checksum(tmp)}
    tmp.replace(dest.with_suffix(".gguf"))
    p.c.save(dest, cfg, data, lambda f: checked(w, f, True))
    print("Verified decoded matrices", w, len(SITES), size, flush=True)


def job(w):
    from campaign import Work

    return Work(
        "route-expand-" + w,
        marker(w),
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--route-expand", w),
        (v.u.DONE,),
    )


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        expand(*sys.argv[1:])
