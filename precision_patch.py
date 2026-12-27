"""Copy BF16 tensors into a compact GGUF, retaining every other Q4_K_M tensor bit."""

import argparse
import struct

from binding_portable import checksum
from closing_edit import LAB, SOURCE
from inquiry import write
from portable_reasoning import export_info
from width_study import read

BASE = LAB / SOURCE / "portable"
ARMS = {
    "early": ("Query and value, layers 4–9", 4, "qv"),
    "late": ("Query and value, layers 16–21", 16, "qv"),
    "query": ("Query, layers 4–9", 4, "q"),
    "value": ("Value, layers 4–9", 4, "v"),
}
FMT = "Q4_K_M"


def selected(arm):
    _, start, letters = ARMS[arm]
    return [
        f"blk.{i}.attn_{k}.weight" for i in range(start, start + 6) for k in letters
    ]


def base_info(arm):
    bf, q = (export_info(SOURCE, key) for key in ("BF16", FMT))
    if (
        bf["sha256"] != q["bf16"]
        or bf["source"] != q["source"]
        or bf["parameters"] != q["parameters"]
    ):
        raise ValueError("Unmatched source models")
    return {
        "source": bf["source"],
        "parameters": bf["parameters"],
        "bf16": bf["sha256"],
        "q4": q["sha256"],
        "restored": selected(arm),
    }


def file(arm):
    if arm not in ARMS:
        raise ValueError("Unregistered mixed format")
    return BASE / f"mixed-{arm}.gguf"


def marker(arm):
    return file(arm).with_suffix(".json")


def checked(arm):
    info = read(marker(arm))
    expected = base_info(arm)
    if (
        any(info[k] != v for k, v in expected.items())
        or info["bytes"] != file(arm).stat().st_size
    ):
        raise ValueError("Wrong hybrid")
    if (
        not export_info(SOURCE, FMT)["bytes"]
        < info["bytes"]
        < export_info(SOURCE, "BF16")["bytes"]
    ):
        raise ValueError("Invalid hybrid size")
    return info


def dimensions(t):
    # llama-quantize writes out all four axes, including trailing singletons.
    shape = tuple(map(int, t.shape))
    if not 1 <= len(shape) <= 4 or min(shape) < 1:
        raise ValueError("Unexpected dimensions")
    return shape + (1,) * (4 - len(shape))


def header_and_tensors(q, bf, arm):
    return combine(q, bf, set(selected(arm)), ("Q4_K", "Q6_K"), "BF16")


def combine(q, bf, names, from_types, to_type):
    """Copy a strict subset of like-shaped tensors from a matching GGUF."""
    by_name = {t.name: t for t in bf.tensors}
    if (
        set(by_name) != {t.name for t in q.tensors}
        or len(by_name) != 236
        or not names <= set(by_name)
        or q.byte_order != "I"
        or bf.byte_order != "I"
    ):
        raise ValueError("Unexpected GGUF inventory")
    header = bytearray(q.data[: q.data_offset])
    chosen = []
    offset = 0
    for t in q.tensors:
        source = by_name[t.name] if t.name in names else t
        if dimensions(t) != dimensions(source) or source.n_bytes % q.alignment:
            raise ValueError("Incompatible shape or padding")
        if t.name in names and (
            source.tensor_type.name != to_type or t.tensor_type.name not in from_types
        ):
            raise ValueError("Unexpected original encoding")
        p = t.field.offset + sum(z.nbytes for z in t.field.parts[:4])
        if struct.unpack_from("<IQ", header, p) != (
            int(t.tensor_type),
            t.data_offset - q.data_offset,
        ):
            raise ValueError("Wrong GGUF tensor directory")
        struct.pack_into("<IQ", header, p, int(source.tensor_type), offset)
        chosen.append(source)
        offset += source.n_bytes
    return header, chosen


def verify_tensors(model, header, selected_tensors):
    import numpy as np

    if bytes(model.data[: model.data_offset]) != header:
        raise ValueError("Metadata mismatch")
    for x, y in zip(model.tensors, selected_tensors, strict=True):
        if (
            x.name != y.name
            or x.tensor_type != y.tensor_type
            or dimensions(x) != dimensions(y)
            or not np.array_equal(
                x.data.view(np.uint8).ravel(), y.data.view(np.uint8).ravel()
            )
        ):
            raise ValueError("Hybrid tensor mismatch")


def build():
    from gguf import GGUFReader

    models = []
    for fmt in (FMT, "BF16"):
        source = BASE / (fmt + ".gguf")
        if checksum(source) != export_info(SOURCE, fmt)["sha256"]:
            raise ValueError("Invalid input file")
        models.append(GGUFReader(str(source)))
    for arm in ARMS:
        header, tensors = header_and_tensors(*models, arm)
        dest = file(arm)
        tmp = dest.with_suffix(".partial")
        if marker(arm).exists():
            if checksum(dest) != checked(arm)["sha256"]:
                raise ValueError("Changed mixed GGUF")
            verify_tensors(GGUFReader(str(dest)), header, tensors)
            continue
        with tmp.open("wb") as out:
            out.write(header)
            for t in tensors:
                out.write(memoryview(t.data).cast("B"))
        verify_tensors(GGUFReader(str(tmp)), header, tensors)
        info = {**base_info(arm), "bytes": tmp.stat().st_size, "sha256": checksum(tmp)}
        if dest.exists() and checksum(dest) != info["sha256"]:
            raise ValueError("Conflicting file on resume")
        tmp.replace(dest)
        write(marker(arm), info)
        print(arm, len(selected(arm)), checked(arm)["bytes"], flush=True)
    if checked("early")["bytes"] != checked("late")["bytes"]:
        raise ValueError("Control is not size matched")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
