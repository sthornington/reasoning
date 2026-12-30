"""Cut 260 packed groups and export matched, single-file LoRA repairs."""

import os
import struct
from pathlib import Path

import dense_recover_hidden as native
import dense_recover_math as f
from binding_portable import checksum

c = native.c
ROOT = c.ROOT
DONE = ROOT / "exports.json"
LOCAL, RAW_FIT, CONDITIONAL, FIT = ARMS = (
    "local",
    "local-fit",
    "conditional",
    "conditional-fit",
)
BASE, RESET = "parent", "reopen"
ORDER = (BASE, *ARMS, RESET)
SAVED = 26 * f.DROP * f.HIDDEN * 3
PARAMS = c.d.PARAMS - SAVED * f.BLOCK
SIZE = c.d.SIZE - c.d.SAVED - SAVED * f.PACKED
ADAPTER_PARAMS = 26 * (f.WIDTH + f.HIDDEN) * (4 + f.RANK)
PARENT_ADAPTER = 16 * (f.FULL + f.HIDDEN) * 4


def paths(k):
    if k not in ORDER:
        raise ValueError("Invalid deletion")
    if k in (BASE, RESET):
        return c.BASE, c.TOOL
    return ROOT / (k.split("-")[0] + ".base.gguf"), ROOT / (k + ".gguf")


def layout(q):
    """The three Q3_K matrices change shape. Keep header length and all other types."""
    header = bytearray(q.data[: q.data_offset])
    field = q.fields["mistral3.feed_forward_length"]
    pos = field.offset + sum(p.nbytes for p in field.parts[: field.data[0]])
    if struct.unpack_from("<II", header, pos - 4) != (4, f.FULL):
        raise ValueError("Unexpected architecture")
    struct.pack_into("<I", header, pos, f.WIDTH)
    cursor = 0
    offsets = {}
    for tensor in q.tensors:
        pos = tensor.field.offset + sum(p.nbytes for p in tensor.field.parts[:4])
        tp = int(tensor.tensor_type)
        if struct.unpack_from("<IQ", header, pos) != (
            tp,
            tensor.data_offset - q.data_offset,
        ):
            raise ValueError("Wrong input offset")
        size = tensor.n_bytes
        name = tensor.name.split(".")[-2]
        if name in ("ffn_gate", "ffn_up", "ffn_down"):
            down = name == "ffn_down"
            dims = (f.FULL, f.HIDDEN, 1, 1) if down else (f.HIDDEN, f.FULL, 1, 1)
            if (
                tensor.tensor_type.name != "Q3_K"
                or struct.unpack_from("<4Q", header, pos - 32) != dims
                or size != f.HIDDEN * f.GROUPS * f.PACKED
            ):
                raise ValueError("Changed packing")
            struct.pack_into("<Q", header, pos - 32 if down else pos - 24, f.WIDTH)
            size = f.HIDDEN * (f.GROUPS - f.DROP) * f.PACKED
        if size % q.alignment:
            raise ValueError("Invalid alignment")
        struct.pack_into("<Q", header, pos + 4, cursor)
        offsets[tensor.name] = (q.data_offset + cursor, size)
        cursor += size
    if cursor + q.data_offset != SIZE:
        raise ValueError("Unexpected file size")
    return header, offsets


def packed(tensor, n):
    if ".ffn_down." in tensor.name:
        return tensor.data.reshape(f.HIDDEN, n, f.PACKED).transpose(1, 0, 2)
    return tensor.data.reshape(n, f.BLOCK, -1)


def export(gg, q, records, k):
    import numpy as np

    import ffn_residual

    dest = paths(k)[0]
    tmp = dest.with_suffix(".partial")
    head, offsets = layout(q)
    layers = {
        f"blk.{i}.ffn_{role}.weight": i
        for i in range(26)
        for role in ("up", "gate", "down")
    }
    keep = [
        [j for j in range(f.GROUPS) if j not in z["scores"][k]["drop"]] for z in records
    ]
    with tmp.open("wb") as out:
        out.write(head)
        for t in q.tensors:
            data = t.data
            if t.name in layers:
                data = packed(t, f.GROUPS)[keep[layers[t.name]]]
                if ".ffn_down." in t.name:
                    data = data.transpose(1, 0, 2)
            ffn_residual.write_at(out, offsets, t.name, np.ascontiguousarray(data))
    after = gg.GGUFReader(str(tmp))
    if (
        bytes(after.data[: after.data_offset]) != head
        or tmp.stat().st_size != SIZE
        or sum(int(t.n_elements) for t in after.tensors) != PARAMS
        or after.fields["mistral3.feed_forward_length"].contents() != f.WIDTH
    ):
        raise ValueError("Wrong physical shape")
    for t, z in zip(q.tensors, after.tensors, strict=True):
        if t.name != z.name or t.tensor_type != z.tensor_type:
            raise ValueError("Reordered or requantized")
        if t.name in layers:
            old = packed(t, f.GROUPS)
            new = packed(z, f.GROUPS - f.DROP)
            if any(
                not np.array_equal(old[i], data)
                for i, data in zip(keep[layers[t.name]], new, strict=True)
            ):
                raise ValueError("Surviving groups changed")
        elif not np.array_equal(t.data, z.data):
            raise ValueError("Unselected tensor changed")
    sha = checksum(tmp)
    if dest.exists() and checksum(dest) != sha:
        raise ValueError("Unexpected existing deployment")
    tmp.replace(dest)
    return sha


def setup():
    return {
        "driver": checksum(Path(__file__)),
        "math": checksum(Path(f.__file__)),
        "recording": c.read(native.SEEN)["digest"],
        "inputs": native.config(),
    }


def files(file=DONE):
    data = c.load(file, setup())
    rows = data["layers"]
    outputs = data["files"]
    if (
        len(rows) != 26
        or set(outputs) != set(ARMS)
        or len({r["adapter"] for r in outputs.values()}) != 4
        or len({r["model"] for r in outputs.values()}) != 2
        or len({r["extra"] for r in outputs.values()}) != 1
    ):
        raise ValueError("Incomplete exports")
    for k, info in outputs.items():
        base, tool = paths(k)
        if (
            base.stat().st_size != SIZE
            or tool.stat().st_size != info["extra"]
            or info["model"] != outputs[k.split("-")[0]]["model"]
        ):
            raise ValueError("Unmatched deployment size")
    for z in rows:
        anchors = set(z["anchors"])
        if (
            len(anchors) != f.ANCHORS
            or not anchors <= set(range(f.GROUPS - 1))
            or set(z["scores"]) != set(ARMS)
        ):
            raise ValueError("Invalid retained directions")
        for k, item in z["scores"].items():
            drop = item["drop"]
            if (
                len(drop) != f.DROP
                or sorted(set(drop)) != drop
                or drop[-1] != f.GROUPS - 1
                or drop[0] < 0
                or set(drop) & anchors
                or drop != z["scores"][k.split("-")[0]]["drop"]
                or any(
                    not 0 <= x < 1e6
                    for x in (*item["train"], *item["check"], *z["replay"])
                )
            ):
                raise ValueError("Invalid cut or measurement")
    return data


def verify(k):
    model, tool = paths(k)
    if k in (BASE, RESET):
        return c.verify_source()
    info = files()["files"][k]
    if checksum(model) != info["model"] or checksum(tool) != info["adapter"]:
        raise ValueError("Deployment changed")
    return info


def measurements():
    import numpy as np

    return (
        np.memmap(c.BINARY, mode="r", dtype="<f4", shape=(768, c.trace.STRIDE // 4)),
        np.memmap(native.BINARY, mode="r", dtype="<f4", shape=(768, 26, f.FULL)),
    )


def build():
    if DONE.exists():
        return files()
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    os.environ["OMP_NUM_THREADS"] = "3"
    import numpy as np
    import torch

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    torch.set_float32_matmul_precision("highest")
    cfg = setup()
    native.checked()
    c.checked()
    src = c.verify_source()
    gg = bit_tensors.library()
    q = gg.GGUFReader(str(c.BASE))
    source = load(gg, c.TOOL)
    if (
        set(source) != {n for i in c.t.trained.SITES for n in f.names(i)}
        or sum(m.size for m in source.values()) != PARENT_ADAPTER
    ):
        raise ValueError("Unexpected training factors")
    tables = {t.name: t for t in q.tensors}
    inputs, states = measurements()
    records = []
    edits = {k: {} for k in ARMS}
    for i in range(26):
        x = inputs[:, 6144 * i : 6144 * (i + 1)]
        real = x[:, 3072:] - x[:, :3072]
        hidden, y = f.features(gg, tables, source, states[:, i], i, "cuda")
        record, mats = f.design(hidden, y, real, source, i)
        del hidden, y
        records.append(record)
        for k in ARMS:
            edits[k].update(mats[k])
        print("Verified layer fit", i, flush=True)
    if not any(
        rec["scores"][LOCAL]["drop"] != rec["scores"][CONDITIONAL]["drop"]
        for rec in records
    ):
        raise ValueError("Equivalent cuts")
    models = {k: export(gg, q, records, k) for k in (LOCAL, CONDITIONAL)}
    outputs = {}
    for k, mat in edits.items():
        _, file = paths(k)
        save_adapter(gg, file, mat, 52)
        back = load(gg, file)
        if sum(m.size for m in back.values()) != ADAPTER_PARAMS or any(
            not np.array_equal(m, back[n]) for n, m in mat.items()
        ):
            raise ValueError("Different repair factors")
        outputs[k] = {
            "model": models[k.split("-")[0]],
            "adapter": checksum(file),
            "extra": file.stat().st_size,
        }
    if c.verify_source() != src or cfg != setup():
        raise ValueError("Changed inputs")
    c.save(DONE, cfg, {"layers": records, "files": outputs}, files)
    print(
        "Verified exports",
        PARAMS + ADAPTER_PARAMS,
        SIZE + outputs[FIT]["extra"],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "recoverable-build",
        DONE,
        ("./torch-run", "dense_recover_pack.py"),
        (native.SEEN,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
