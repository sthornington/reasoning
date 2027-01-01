"""Select complete attention groups using matched development activations.

Write two equally small models by copying quantized blocks verbatim. The
second model contains exactly the groups omitted from the first.
"""

import itertools
import math
import struct
from pathlib import Path

import bit_tensors
import dense_three_depth as depth
import dense_three_gqa_trace as tr
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT, D = tr.ROOT, tr.DEPTH
READY = ROOT / "export.json"
COSTS = ("shared", "premise", "instruction", "interaction", "stop", "evidence")
BASE, SELECTED, OPPOSITE, RESET = ORDER = ("joint", "selected", "opposite", "restore")
CUTS = (SELECTED, OPPOSITE)
W, G, Q, KV = 2816, 8, 512, 128
SAVED = D * (G // 2) * 2 * (Q + KV) * W
SMALLER = 157_808_640
LAYOUT = {
    "attn_q": (W, Q * G),
    "attn_k": (W, KV * G),
    "attn_v": (W, KV * G),
    "attn_output": (Q * G, W),
}


def moments(parts, index, stop):
    """Six exact Grams across group contributions at output coordinates."""
    import numpy as np

    n = index.size
    if (
        parts.ndim != 3
        or parts.shape[1] != G
        or index.shape != (n // 4, 4)
        or sorted(index.ravel()) != list(range(n))
        or not 0 < n < n + stop < len(parts)
    ):
        raise ValueError("Bad contrast layout")
    contrasts = depth.c.m.capture.components(parts[index])
    rows = [contrasts[:, k] for k in range(4)] + [
        parts[n : n + stop],
        parts[n + stop :],
    ]
    matrices = []
    for x in rows:
        flat = np.ascontiguousarray(x.transpose(1, 0, 2), dtype="d").reshape(G, -1)
        gram = flat @ flat.T
        if not np.isfinite(gram).all() or gram.sum() <= 0:
            raise ValueError("Missing contribution energy")
        matrices.append(gram / gram.sum())
    return np.stack(matrices)


def choose(m):
    import numpy as np

    if m.shape != (len(COSTS), G, G) or not np.isfinite(m).all():
        raise ValueError("Wrong group statistics")

    def loss(ids):
        z = np.zeros(G)
        z[list(ids)] = 1
        return (z @ m @ z).tolist()

    def objective(ids):
        err = loss(ids)
        return max(err), sum(err), ids

    drop = min(itertools.combinations(range(G), G // 2), key=objective)
    keep = tuple(i for i in range(G) if i not in drop)
    return {"keep": list(keep), SELECTED: loss(drop), OPPOSITE: loss(keep)}


def fit(gg, reader, states):
    import numpy as np

    tensors = {t.name: t for t in reader.tensors}
    index = depth.index()
    for i in range(D):
        t = tensors[f"blk.{i}.attn_output.weight"]
        if t.tensor_type.name != "Q4_K" or t.shape.tolist() != [Q * G, W, 1, 1]:
            raise ValueError("Unexpected projection")
        w = gg.dequantize(t.data.reshape(W, -1), t.tensor_type).reshape(W, G, Q)
        x = np.ascontiguousarray(states[:, i]).reshape(tr.N, G, Q)
        contributions = np.empty((tr.N, G, W), dtype="f4")
        for k in range(G):
            contributions[:, k] = x[:, k] @ w[:, k].T
        result = choose(moments(contributions, index, tr.STOP))
        print("Verified group costs", i, round(max(result[SELECTED]), 5), flush=True)
        yield result


def architecture(reader, groups):
    expected = {
        "head_count": 4 * groups,
        "head_count_kv": groups,
        "key_length": KV,
        "value_length": KV,
    }
    if int(reader.fields["mistral3.block_count"].contents()) != D:
        raise ValueError("Wrong number of layers")
    for key, num in expected.items():
        if int(reader.fields["mistral3.attention." + key].contents()) != num:
            raise ValueError("Unexpected architecture")


def layout(reader):
    architecture(reader, G)
    header = bytearray(reader.data[: reader.data_offset])
    for key, number in (("head_count", 4 * G), ("head_count_kv", G)):
        field = reader.fields["mistral3.attention." + key]
        pos = field.offset + sum(x.nbytes for x in field.parts[: field.data[0]])
        if struct.unpack_from("<II", header, pos - 4) != (4, number):
            raise ValueError("Wrong metadata encoding")
        struct.pack_into("<I", header, pos, number // 2)
    offsets = {}
    cursor = 0
    required = {f"blk.{i}.{key}.weight" for i in range(D) for key in LAYOUT}
    for t in reader.tensors:
        pos = t.field.offset + sum(x.nbytes for x in t.field.parts[:4])
        if struct.unpack_from("<IQ", header, pos) != (
            int(t.tensor_type),
            t.data_offset - reader.data_offset,
        ):
            raise ValueError("Unexpected tensor position")
        key = t.name.split(".")[-2]
        size = int(t.n_bytes)
        if key in LAYOUT:
            required.remove(t.name)
            shape = (*LAYOUT[key], 1, 1)
            axis = int(key != "attn_output")
            if struct.unpack_from(
                "<4Q", header, pos - 32
            ) != shape or t.tensor_type.name not in (
                ("Q4_K", "Q6_K") if key == "attn_v" else ("Q4_K",)
            ):
                raise ValueError("Unexpected quantization or shape")
            struct.pack_into("<Q", header, pos - 32 + 8 * axis, shape[axis] // 2)
            size //= 2
        struct.pack_into("<Q", header, pos + 4, cursor)
        offsets[t.name] = (reader.data_offset + cursor, size)
        cursor += size
        if cursor % reader.alignment:
            raise ValueError("Unaligned tensor")
    if required or reader.data_offset + cursor != reader.data.nbytes - SMALLER:
        raise ValueError("Mismatched byte budget")
    return header, offsets


def select(data, key, ids):
    import numpy as np

    if (
        len(ids) != G // 2
        or sorted(set(ids)) != list(ids)
        or min(ids) < 0
        or max(ids) >= G
    ):
        raise ValueError("Expected four distinct ordered groups")
    if key == "attn_output":
        return np.ascontiguousarray(data.reshape(W, G, -1)[:, list(ids)])
    if key not in LAYOUT:
        raise ValueError("Unexpected group tensor")
    return data.reshape(G, -1)[list(ids)]


def tensor(t, plan):
    key = t.name.split(".")[-2]
    if key not in LAYOUT:
        return t.data
    return select(t.data, key, plan[int(t.name.split(".")[1])])


def path(arm):
    if arm not in CUTS:
        raise ValueError("Unknown group selection")
    return ROOT / (arm + ".gguf")


def plan_for(rows, arm):
    if arm not in CUTS or len(rows) != D:
        raise ValueError("Missing selection")
    out = []
    for r in rows:
        ids = r["keep"]
        if (
            len(ids) != G // 2
            or sorted(set(ids)) != ids
            or not set(ids) <= set(range(G))
            or any(
                len(r[a]) != len(COSTS)
                or any(not math.isfinite(v) or v < -1e-9 for v in r[a])
                for a in CUTS
            )
            or max(r[SELECTED]) > max(r[OPPOSITE]) + 1e-9
        ):
            raise ValueError("Bad selection")
        out.append(ids if arm == SELECTED else [i for i in range(G) if i not in ids])
    return out


def export(gg, reader, rows, arm, ref):
    import numpy as np

    plan = plan_for(rows, arm)
    header, offsets = layout(reader)
    dest = path(arm)
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(header)
        for t in reader.tensors:
            start, size = offsets[t.name]
            data = tensor(t, plan)
            if (
                f.tell() != start
                or data.nbytes != size
                or f.write(memoryview(data).cast("B")) != size
            ):
                raise ValueError("Tensor write failed")
    saved = gg.GGUFReader(str(tmp))
    architecture(saved, G // 2)
    if (
        bytes(saved.data[: saved.data_offset]) != header
        or sum(int(t.n_elements) for t in reader.tensors)
        - sum(int(t.n_elements) for t in saved.tensors)
        != SAVED
        or tmp.stat().st_size + SMALLER != reader.data.nbytes
    ):
        raise ValueError("Bad reloaded model size")
    for old, new in zip(reader.tensors, saved.tensors, strict=True):
        if (
            old.name != new.name
            or old.tensor_type != new.tensor_type
            or offsets[old.name] != (new.data_offset, new.n_bytes)
            or not np.array_equal(
                tensor(old, plan).view("u1").ravel(), new.data.view("u1").ravel()
            )
        ):
            raise ValueError("Changed surviving weight")
    tmp.replace(dest)
    return {
        **ref,
        "model": checksum(dest),
        "parameters": ref["parameters"] - SAVED,
        "bytes": ref["bytes"] - SMALLER,
    }


def before():
    return tr.word.deployment(tr.word.PLUS)


def config():
    return {
        "driver": checksum(SCRIPT),
        "analysis": checksum(Path(depth.c.m.capture.__file__)),
        "index": checksum(depth.SCRIPT),
        "capture": read(tr.READY)["digest"],
        "base": before()[1],
        "scores": digest(COSTS),
    }


def checked(file=READY, verify=False):
    doc = tr.j.c.load(file, config())
    _, ref, files, _ = before()
    if (
        set(doc["files"]) != set(CUTS)
        or len({r["model"] for r in doc["files"].values()}) != 2
    ):
        raise ValueError("Expected two compact files")
    for arm, r in doc["files"].items():
        plan_for(doc["rows"], arm)
        if (
            r
            != {
                **ref,
                "model": r["model"],
                "bytes": ref["bytes"] - SMALLER,
                "parameters": ref["parameters"] - SAVED,
            }
            or path(arm).stat().st_size + files[1].stat().st_size != r["bytes"]
        ):
            raise ValueError("Changed deployment")
        if verify:
            tr.t.c.tr.r.t.a.verify(r, (path(arm), files[1]))
    return doc


def deployment(arm):
    n, ref, files, v = before()
    if arm in (BASE, RESET):
        return n, ref, files, v
    return n, checked()["files"][arm], (path(arm), files[1]), v


def run():
    import numpy as np

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    _, ref, files, _ = before()
    tr.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(files[0]))
    adapter = gg.GGUFReader(str(files[1]))
    if any(".attn_" in t.name for t in adapter.tensors):
        raise ValueError("Adapter requires coordinated packing")
    layout(reader)
    states = np.memmap(tr.checked(), mode="r", dtype="<f4", shape=(tr.N, D, G * Q))
    rows = list(fit(gg, reader, states))
    refs = {arm: export(gg, reader, rows, arm, ref) for arm in CUTS}
    tr.t.c.tr.r.t.a.verify(ref, files)
    tr.j.c.save(READY, cfg, {"files": refs, "rows": rows}, lambda f: checked(f, True))
    print("Reloaded equal-size attention cuts", refs[SELECTED]["bytes"], flush=True)


def job():
    from campaign import Work

    return Work(
        "group-pack",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-gqa"),
        (tr.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
