"""Physically slice the shared width, with a byte check on every retained code."""

import struct
from pathlib import Path

import dense_stream_plan as plan
from binding_portable import checksum
from followups import row
from width_study import read

c = plan.c
ROOT = plan.ROOT
DONE = ROOT / "deployments.json"
FULL, CUT, WIDTH = plan.FULL, plan.CUT, plan.WIDTH
BASE, RESET = "parent", "restore"
# The mean state loss and the worst change loss both selected the last group.
ARMS = (plan.PAIR, plan.RANDOM, plan.WORST)
ORDER = (BASE, *ARMS, RESET)
EXPECTED = {plan.PAIR: 11, plan.ENERGY: 11, plan.RANDOM: 4, plan.WORST: 0}
PARAMS = c.d.PARAMS + 16 * (8448 + FULL) * 4
SMALL = 2975287040
BYTES = 1397241088
ARCH = "mistral3.embedding_length"


def paths(arm):
    if arm in (BASE, RESET):
        return c.BASE, c.TOOL
    if arm not in ARMS:
        raise ValueError("Unregistered residual width")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".lora.gguf")


def config():
    if plan.checked()["selected"] != EXPECTED:
        raise ValueError("Residual selection changed")
    return {
        "writer": checksum(Path(__file__)),
        "plan": read(plan.PLAN)["digest"],
        "layout": checksum(Path(plan.__file__)),
        "adapter": checksum(Path("rule_vote_rank.py")),
        "source": read(c.SEEN)["config"]["reference"],
    }


def header(q):
    h = bytearray(q.data[: q.data_offset])
    field = q.fields[ARCH]
    ptr = field.offset + sum(t.nbytes for t in field.parts[: field.data[0]])
    if struct.unpack_from("<II", h, ptr - 4) != (4, FULL):
        raise ValueError("Unexpected residual size")
    struct.pack_into("<I", h, ptr, WIDTH)
    offsets = {}
    start = 0
    for t in q.tensors:
        pos = t.field.offset + sum(p.nbytes for p in t.field.parts[:4])
        shape = tuple(int(x) for x in t.shape)
        if (
            len(shape) != 4
            or shape.count(FULL) != 1
            or FULL not in shape[:2]
            or shape[2:] != (1, 1)
            or struct.unpack_from("<4QIQ", h, pos - 32)
            != (*shape, int(t.tensor_type), t.data_offset - q.data_offset)
        ):
            raise ValueError("Unexpected shared axis")
        j = shape.index(FULL)
        struct.pack_into("<Q", h, pos - 32 + 8 * j, WIDTH)
        struct.pack_into("<Q", h, pos + 4, start)
        if t.n_bytes % 12 or (11 * (t.n_bytes // 12)) % q.alignment:
            raise ValueError("Unaligned output")
        length = 11 * (t.n_bytes // 12)
        offsets[t.name] = (q.data_offset + start, length)
        start += length
    if start + q.data_offset != c.BASE.stat().st_size - 126173184:
        raise ValueError("Miscounted base model storage")
    return h, offsets


def keep(data, axis, index):
    import numpy as np

    if index not in range(12) or data.shape[axis] % 12:
        raise ValueError("Bad partition")
    chunks = np.split(data, 12, axis=axis)
    return np.concatenate(chunks[:index] + chunks[index + 1 :], axis=axis)


def matches(a, b, axis, j):
    import numpy as np

    if a.shape[axis] % 12 or j not in range(12) or a.dtype != b.dtype:
        return False
    raw = np.moveaxis(a, axis, 0)
    new = np.moveaxis(b, axis, 0)
    width = len(raw) // 12
    pos = j * width
    if a.itemsize > 1:
        raw = raw.view(np.dtype("V" + str(a.itemsize)))
        new = new.view(np.dtype("V" + str(b.itemsize)))
    return np.array_equal(raw[:pos], new[:pos]) and np.array_equal(
        raw[pos + width :], new[pos:]
    )


def export(gg, q, a, arm):
    import numpy as np

    import ffn_residual
    from rule_vote_rank import save_adapter

    model, adapter = paths(arm)
    block = EXPECTED[arm]
    tmp = model.with_suffix(".pending")
    metadata, offsets = header(q)
    with tmp.open("wb") as f:
        f.write(metadata)
        for t in q.tensors:
            axis = -1 - int(t.shape[1] == FULL)
            cropped = keep(t.data, axis, block)
            ffn_residual.write_at(f, offsets, t.name, np.ascontiguousarray(cropped))
    fresh = gg.GGUFReader(str(tmp))
    if int(fresh.fields[ARCH].contents()) != WIDTH or any(
        int(fresh.fields["mistral3.attention." + k + "_length"].contents()) != 128
        for k in ("key", "value")
    ):
        raise ValueError("Changed head width")
    count = 0
    for t, u in zip(q.tensors, fresh.tensors, strict=True):
        expect = tuple(WIDTH if x == FULL else x for x in t.shape)
        if (
            t.name != u.name
            or u.tensor_type != t.tensor_type
            or tuple(u.shape) != expect
            or not matches(t.data, u.data, -1 - int(t.shape[1] == FULL), block)
        ):
            raise ValueError("Base slice mismatch: " + t.name)
        count += int(u.n_elements)
    if (
        float(a.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8
        or len(a.tensors) != 32
    ):
        raise ValueError("Incorrect search adapter")
    matrices = {}
    for t in a.tensors:
        if t.name.endswith(".ffn_down.weight.lora_a") and tuple(t.data.shape) == (
            4,
            8448,
        ):
            data = t.data
        elif t.name.endswith(".ffn_down.weight.lora_b") and tuple(t.data.shape) == (
            FULL,
            4,
        ):
            data = keep(t.data, 0, block)
            if not matches(t.data, data, 0, block):
                raise ValueError("Adapter slice mismatch")
        else:
            raise ValueError("Unknown adapter projection")
        matrices[t.name] = data
        count += int(data.size)
    save_adapter(gg, adapter, matrices, 32)
    size = tmp.stat().st_size + adapter.stat().st_size
    if size != BYTES or count != SMALL:
        raise ValueError(f"Unexpected stored size {size} or count {count}")
    tmp.replace(model)
    print("Verified GGUF and adapter", arm, block, size, count, flush=True)
    return {
        "model": checksum(model),
        "adapter": checksum(adapter),
        "parameters": count,
        "bytes": size,
        "block": block,
    }


def records(path=DONE):
    data = c.load(path, config())
    if set(data) != set(ARMS) or any(
        len({v[q] for v in data.values()}) != len(ARMS) for q in ("model", "adapter")
    ):
        raise ValueError("Missing or duplicated width cuts")
    for arm, v in data.items():
        if (
            v["parameters"] != SMALL
            or v["block"] != EXPECTED[arm]
            or v["bytes"] != BYTES
            or sum(x.stat().st_size for x in paths(arm)) != BYTES
        ):
            raise ValueError("Changed deployment")
    return data


def verify(arm):
    if arm in (BASE, RESET):
        return c.verify_source()
    info = records()[arm]
    if any(
        checksum(path) != info[key]
        for path, key in zip(paths(arm), ("model", "adapter"), strict=True)
    ):
        raise ValueError("Stored residual cut changed")
    return info


def prepare():
    import bit_tensors

    if DONE.exists():
        for k in ARMS:
            verify(k)
        return
    gg = bit_tensors.library()
    cfg = config()
    before = c.verify_source()
    q, a = (gg.GGUFReader(str(f)) for f in paths(BASE))
    if sum(int(t.n_elements) for reader in (q, a) for t in reader.tensors) != PARAMS:
        raise ValueError("Unexpected source deployment")
    data = {k: export(gg, q, a, k) for k in ARMS}
    if c.verify_source() != before or cfg != config():
        raise ValueError("Source changed while exporting")
    c.save(DONE, cfg, data, records)


def report():
    if not DONE.exists():
        return []
    data = records()
    start = sum(f.stat().st_size for f in paths(BASE))
    return [
        "**Actual files after reducing the shared width.** Counts include the attached adapter. All surviving base codes and adapter entries were checked after reloading. Paired and quiet are the same file. Reducing the residual width leaves every attention head and feed-forward channel in place.",
        "",
        "| Choice | Group | Width | Parameters | Bytes | Saved bytes |",
        "|---|---:|---:|---:|---:|---:|",
        row(BASE, "—", FULL, PARAMS, start, 0),
        *(row(k, data[k]["block"], WIDTH, SMALL, BYTES, start - BYTES) for k in ARMS),
        "",
    ]


def jobs():
    from campaign import Work

    yield plan.job()
    yield Work(
        "stream-export",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--stream-export"),
        (plan.PLAN,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        prepare()
