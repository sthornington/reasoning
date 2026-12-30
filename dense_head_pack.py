"""Full 16-query, 8-KV dense exports retaining existing key and value lengths."""

import hashlib
import struct
from pathlib import Path

import dense_head_capture as h
import ffn_residual as quant
from binding_portable import checksum
from width_study import read

s = h.s
ROOT = h.ROOT / "exports"
DONE = ROOT / "packed.json"
SAVED = 26 * 2 * 16 * 128 * 3072
PARAMS = s.c.d.PARAMS - SAVED
WIDTH = 2048
REDUCTION = SAVED // 256 * 144
META = "mistral3.attention."
Q = "attn_q"
O = "attn_output"


def source():
    return s.files(s.WIDE)[0]


def file(k):
    if k not in h.ARMS:
        raise ValueError("Unknown condition")
    return ROOT / (k + ".gguf")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "selections": read(h.READY)["digest"],
        "source": s.files(s.WIDE)[1],
        "packing": checksum(Path(quant.__file__)),
        "library": checksum(quant.o.LIB),
    }


def architecture(reader, count):
    expected = {
        "head_count": count,
        "head_count_kv": 8,
        "key_length": 128,
        "value_length": 128,
    }
    for key, number in expected.items():
        if int(reader.fields[META + key].contents()) != number:
            raise ValueError("Unexpected architecture")


def layout(reader):
    architecture(reader, 32)
    header = bytearray(reader.data[: reader.data_offset])
    heads = reader.fields[META + "head_count"]
    pos = heads.offset + sum(z.nbytes for z in heads.parts[: heads.data[0]])
    if struct.unpack_from("<II", header, pos - 4) != (4, 32):
        raise ValueError("Unexpected count")
    struct.pack_into("<I", header, pos, 16)
    offsets = {}
    cursor = 0
    edited = 0
    for t in reader.tensors:
        pos = t.field.offset + sum(z.nbytes for z in t.field.parts[:4])
        if struct.unpack_from("<IQ", header, pos) != (
            int(t.tensor_type),
            t.data_offset - reader.data_offset,
        ):
            raise ValueError("Wrong offset")
        name = t.name.split(".")[-2]
        size = t.n_bytes
        if name in (Q, O):
            shape = (3072, 4096, 1, 1) if name == Q else (4096, 3072, 1, 1)
            if (
                struct.unpack_from("<4Q", header, pos - 32) != shape
                or int(t.tensor_type) != 12
                or size != 4096 * 3072 // 256 * 144
            ):
                raise ValueError("Unexpected head packing")
            struct.pack_into("<Q", header, pos - 24 if name == Q else pos - 32, WIDTH)
            edited += 1
            size //= 2
        struct.pack_into("<Q", header, pos + 4, cursor)
        offsets[t.name] = (reader.data_offset + cursor, size)
        cursor += size
        if cursor % reader.alignment:
            raise ValueError("Changed alignment")
    if (
        edited != 52
        or cursor + reader.data_offset != source()[0].stat().st_size - REDUCTION
    ):
        raise ValueError("Unexpected reduction")
    return header, offsets


def retained(plan):
    return [group * 4 + i for group, (ids, _) in enumerate(plan) for i in ids]


def folded(matrix, plan):
    import numpy as np

    mix = np.asarray([weights for _, weights in plan], dtype="f4")
    return np.ascontiguousarray(
        np.einsum(
            "ngjd,gij->ngid", matrix.reshape(len(matrix), len(plan), 4, -1), mix
        ).reshape(len(matrix), -1)
    )


def selected(data, plan):
    return data.reshape(32, 128, -1)[retained(plan)]


def fingerprint(x):
    return hashlib.sha256(memoryview(x).cast("B")).hexdigest()


def export(gg, reader, k, plan):
    import numpy as np

    header, offsets = layout(reader)
    dest = file(k)
    tmp = dest.with_suffix(".partial")
    records = {}
    errors = []
    with tmp.open("wb") as stream:
        stream.write(header)
        for t in reader.tensors:
            name = t.name.split(".")[-2]
            data = t.data
            if name in (Q, O):
                i = int(t.name.split(".")[1])
                if name == Q:
                    data = selected(t.data, plan[i])
                else:
                    old = gg.dequantize(t.data.reshape(3072, -1), t.tensor_type)
                    target = folded(old, plan[i])
                    data = quant.pack(target, kind=12)
                    realized = gg.dequantize(data, t.tensor_type)
                    ratio = float(
                        np.sum((realized - target) ** 2, dtype="d")
                        / np.sum(target**2, dtype="d")
                    )
                    if not 0 <= ratio < 1:
                        raise ValueError("Corrupt output")
                    errors.append(ratio)
                records[t.name] = fingerprint(data)
            quant.write_at(stream, offsets, t.name, data)
    saved = gg.GGUFReader(str(tmp))
    architecture(saved, 16)
    if (
        bytes(saved.data[: saved.data_offset]) != header
        or sum(int(t.n_elements) for t in saved.tensors) != PARAMS
        or tmp.stat().st_size + REDUCTION != source()[0].stat().st_size
        or len(errors) != 26
    ):
        raise ValueError("Physical size drift")
    for a, b in zip(reader.tensors, saved.tensors, strict=True):
        if (
            a.name != b.name
            or a.tensor_type != b.tensor_type
            or (b.data_offset, b.n_bytes) != offsets[b.name]
        ):
            raise ValueError("Layout drift")
        if a.name in records:
            if records[a.name] != fingerprint(b.data):
                raise ValueError("Incorrect projected weights")
            if a.name.split(".")[-2] == Q and not np.array_equal(
                selected(a.data, plan[int(a.name.split(".")[1])]),
                b.data.reshape(16, 128, -1),
            ):
                raise ValueError("Requantized a surviving query")
        elif not np.array_equal(a.data, b.data):
            raise ValueError("Unrelated tensors changed")
    tmp.replace(dest)
    return {
        "model": checksum(dest),
        "packing": errors,
        "bytes": dest.stat().st_size,
        "parameters": PARAMS,
    }


def checked(path=DONE):
    data = s.c.load(path, config())
    if set(data) != set(h.ARMS) or len({r["model"] for r in data.values()}) != 3:
        raise ValueError("Missing comparisons")
    for k, info in data.items():
        if (
            info["bytes"] != file(k).stat().st_size
            or info["bytes"] + REDUCTION != source()[0].stat().st_size
            or info["model"] != checksum(file(k))
            or info["parameters"] != PARAMS
            or len(info["packing"]) != 26
            or any(not 0 <= e < 1 for e in info["packing"])
        ):
            raise ValueError("Changed file")
    return data


def run():
    import numpy as np

    import bit_tensors

    if DONE.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    source_model, _ = s.verify(s.WIDE)
    plan = h.checked()["choices"]
    gram = np.load(h.GRAM, allow_pickle=False).astype("d")
    if h.choices(gram[:, 0]) != plan:
        raise ValueError("Unreproducible selection")
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(source_model))
    records = {}
    for k in h.ARMS:
        records[k] = export(gg, reader, k, plan[k])
        print(
            "Verified physical cut",
            k,
            records[k]["bytes"],
            records[k]["parameters"],
            flush=True,
        )
    s.verify(s.WIDE)
    if cfg != config():
        raise ValueError("Inputs changed")
    s.c.save(DONE, cfg, records, checked)


def job():
    from campaign import Work

    return Work("head-pack", DONE, ("./torch-run", "dense_head_pack.py"), (h.READY,))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
