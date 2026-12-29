"""Fold the learned residual of ten missing blocks into a retained down projection."""

import math
import struct
from bisect import bisect_left

import bit_tensors
import ffn_residual as packer
import rule_depth_coverage as coverage
import rule_depth_trace as t
import rule_gaps as gaps
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = t.ROOT
DONE = ROOT / "export.json"
ARMS = ("cut", "repack", "repair", "reverse")
CONTRAST = ("paired", "swapped")
KINDS = ("general", "tools", "logic")
SPLITS = ("fit", "select", "check")
PARAMETERS = 2386197504 - t.DROP * 76290048
RIDGE = 0.01


def job():
    from campaign import Work

    return Work("rule-depth-fit", DONE, ("./torch-run", "rule_depth_fit.py"), (t.DONE,))


def path(arm):
    if arm not in (*ARMS, *CONTRAST, *coverage.ARMS, *gaps.ARMS):
        raise ValueError("Unknown repair")
    return ROOT / (arm + ".gguf")


def config():
    trace = t.checked()
    return {
        "version": 1,
        "states": trace["states"],
        "record": digest(read(t.DONE)["config"]),
        "source": read(t.DONE)["config"]["model"],
        "ridge": RIDGE,
        "library": checksum(packer.o.LIB),
        "parameters": PARAMETERS,
        "arms": list(ARMS),
    }


def keep_name(name, start):
    if name in ("token_embd.weight", "output_norm.weight"):
        return name
    if type(start) is int and start in t.STARTS:
        removed = tuple(range(start + 1, start + 1 + t.DROP))
    elif (
        isinstance(start, tuple)
        and len(start) == t.DROP
        and tuple(sorted(set(start))) == start
        and all(type(k) is int and 6 <= k <= 24 for k in start)
    ):
        removed = start
    else:
        raise ValueError("Invalid layout")
    return renumber(name, removed)


def renumber(name, removed):
    if name in ("token_embd.weight", "output_norm.weight"):
        return name
    if not name.startswith("blk."):
        raise ValueError("Unexpected cut")
    _, index, suffix = name.split(".", 2)
    i = int(index)
    if not 0 <= i < 26:
        raise ValueError("Unknown block")
    if i in removed:
        return None
    return f"blk.{i - bisect_left(removed, i)}.{suffix}"


def directory(q, start):
    return directory_plan(q, lambda name: keep_name(name, start), t.DROP, PARAMETERS)


def directory_plan(q, rename, drop, parameters):
    header = bytearray(q.data[: q.tensors[0].field.offset])
    if (
        q.alignment != 32
        or struct.unpack_from("<4sIQ", header) != (b"GGUF", 3, 236)
        or len(q.tensors) != 236
    ):
        raise ValueError("Unexpected model directory")
    f = q.fields["mistral3.block_count"]
    pos = f.offset + sum(a.nbytes for a in f.parts[: f.data[0]])
    if struct.unpack_from("<II", header, pos - 4) != (4, 26):
        raise ValueError("Wrong block count")
    struct.pack_into("<I", header, pos, 26 - drop)
    kept = {}
    offset = 0
    for x in q.tensors:
        name = rename(x.name)
        if name is None:
            continue
        field = x.field
        record = bytes(
            q.data[field.offset : field.offset + sum(a.nbytes for a in field.parts)]
        )
        old = x.name.encode()
        if (
            not record.startswith(struct.pack("<Q", len(old)) + old)
            or x.n_bytes % q.alignment
            or struct.unpack_from("<IQ", record, len(record) - 12)
            != (int(x.tensor_type), x.data_offset - q.data_offset)
            or name in kept
        ):
            raise ValueError("Invalid tensor record")
        new = name.encode()
        header.extend(
            struct.pack("<Q", len(new))
            + new
            + record[8 + len(old) : -8]
            + struct.pack("<Q", offset)
        )
        kept[name] = x
        offset += x.n_bytes
    if (
        len(kept) != 236 - 9 * drop
        or sum(int(x.n_elements) for x in kept.values()) != parameters
    ):
        raise ValueError("Unexpected surviving tensors")
    struct.pack_into("<Q", header, 8, len(kept))
    header.extend(bytes(-len(header) % q.alignment))
    return header, kept, offset + len(header)


def export(gg, q, plan, target, replacement, arm):
    if target not in plan[1] or (replacement is None) != (arm == "cut"):
        raise ValueError("Unspecified edit")
    edits = {} if replacement is None else {target: replacement}
    return write_model(gg, q, plan, edits, path(arm))


def write_model(gg, q, plan, edits, dest, *, drop=t.DROP):
    import numpy as np

    header, kept, size = plan
    tmp = dest.with_suffix(".partial")
    if any(
        k not in kept or v.dtype != np.uint8 or v.nbytes != kept[k].n_bytes
        for k, v in edits.items()
    ):
        raise ValueError("Invalid replacement tensor")

    def raw(name):
        if name in edits:
            return edits[name].reshape(-1)
        x = kept[name]
        return q.data[x.data_offset : x.data_offset + x.n_bytes]

    with tmp.open("wb") as fp:
        fp.write(header)
        for name in kept:
            fp.write(raw(name))
        if fp.tell() != size:
            raise ValueError("Wrong file length")
    check = gg.GGUFReader(str(tmp))
    if (
        [x.name for x in check.tensors] != list(kept)
        or check.data_offset != len(header)
        or check.fields["mistral3.block_count"].contents() != 26 - drop
        or bytes(check.data[: len(header)]) != header
    ):
        raise ValueError("Wrong output directory")
    for x in check.tensors:
        orig = kept[x.name]
        if (
            x.tensor_type != orig.tensor_type
            or not np.array_equal(x.shape, orig.shape)
            or not np.array_equal(
                check.data[x.data_offset : x.data_offset + x.n_bytes], raw(x.name)
            )
        ):
            raise ValueError("Reopened tensor differs")
    tmp.replace(dest)
    return {"bytes": int(size), "sha256": checksum(dest)}


def arrays(positions, site, states=None):
    import numpy as np

    if site not in range(len(t.STARTS)):
        raise ValueError("Unknown cut")
    rows = np.memmap(t.STATES if states is None else states, mode="r", dtype="<f4")
    cursor = 0
    xs, ys, kinds, parts, output = [], [], [], [], []
    for k, split, n, m in positions:
        start = cursor + n * site * (t.WIDTH + t.HIDDEN)
        mid = start + n * t.WIDTH
        end = cursor + n * (len(t.STARTS) * (t.WIDTH + t.HIDDEN) + site * t.HIDDEN)
        xs.append(rows[start:mid].reshape(n, t.WIDTH))
        ys.append(
            (rows[end : end + n * t.HIDDEN] - rows[mid : mid + n * t.HIDDEN]).reshape(
                n, t.HIDDEN
            )
        )
        cursor += n * t.STRIDE
        kinds.extend([k] * n)
        parts.extend([split] * n)
        output.extend([False] * (n - m) + [True] * m)
    if cursor != len(rows):
        raise ValueError("Unexpected trace length")
    return (
        np.vstack(xs),
        np.vstack(ys),
        np.array(kinds),
        np.array(parts),
        np.array(output),
    )


def regress(x, y):
    import numpy as np

    z = x.astype("f8")
    gram = z @ z.T
    penalty = RIDGE * float(np.trace(gram)) / len(z)
    if not 0 < penalty < math.inf:
        raise ValueError("Invalid trace")
    gram.flat[:: len(z) + 1] += penalty
    return (np.linalg.solve(gram, z).T @ y).T.astype("f4")


def errors(actual, prediction, kinds, parts, output):
    import numpy as np

    values = {}
    for split in SPLITS:
        values[split] = {}
        for k in KINDS:
            mask = (parts == split) & (kinds == k) & output
            denom = float(np.linalg.norm(actual[mask]))
            if not 0 < denom < math.inf:
                raise ValueError("Empty target")
            values[split][k] = (
                float(np.linalg.norm(actual[mask] - prediction[mask])) / denom
            )
    return values


def criterion(record):
    return sum(record["repair"]["select"][k] for k in KINDS) / len(KINDS)


def candidate(gg, q, start, positions):
    import numpy as np

    x, y, kinds, parts, output = arrays(positions, t.STARTS.index(start))
    name = f"blk.{start}.ffn_down.weight"
    weight = next(v for v in q.tensors if v.name == name)
    if int(weight.tensor_type) != packer.Q3:
        raise ValueError("Unexpected projection precision")

    def unpack(raw):
        a = gg.dequantize(raw.reshape(t.HIDDEN, -1), weight.tensor_type)
        if a.shape != (t.HIDDEN, t.WIDTH) or not np.isfinite(a).all():
            raise ValueError("Invalid down projection")
        return a

    original = unpack(weight.data)
    wanted = regress(x[parts == "fit"], y[parts == "fit"])
    packed = {"cut": None}
    metrics = {}
    for arm, scale in (("repack", 0), ("repair", 1), ("reverse", -1)):
        raw = packer.pack(np.ascontiguousarray(original + scale * wanted))
        packed[arm] = raw
        metrics[arm] = errors(y, x @ (unpack(raw) - original).T, kinds, parts, output)
    print("After block", start, "selection", round(criterion(metrics), 4), flush=True)
    return name, packed, metrics


def checked():
    doc = read(DONE)
    data = doc["data"]
    metrics = data["metrics"]
    start = data["start"]
    files = data["files"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(files) != set(ARMS)
        or set(metrics) != set(map(str, t.STARTS))
        or start != min(t.STARTS, key=lambda i: criterion(metrics[str(i)]))
        or len({v["bytes"] for v in files.values()}) != 1
        or not 0 < files["cut"]["bytes"] < 1413442464
    ):
        raise ValueError("Changed reduced models")
    for record in metrics.values():
        if set(record) != set(ARMS) - {"cut"}:
            raise ValueError("Missing repair")
        for arm in record.values():
            if set(arm) != set(SPLITS) or any(
                set(v) != set(KINDS) or not all(0 <= f < math.inf for f in v.values())
                for v in arm.values()
            ):
                raise ValueError("Invalid residual error")
    for arm, rec in files.items():
        if (
            path(arm).stat().st_size != rec["bytes"]
            or checksum(path(arm)) != rec["sha256"]
        ):
            raise ValueError("Changed weight file")
    return data


def run():
    cfg = config()
    parent = t.r.model.path("project")
    if checksum(parent) != cfg["source"]:
        raise ValueError("Changed parent")
    gg = bit_tensors.library()
    q = gg.GGUFReader(str(parent))
    positions = read(t.DONE)["config"]["positions"]
    metrics = {}
    best = None
    for start in t.STARTS:
        name, packed, record = candidate(gg, q, start, positions)
        metrics[str(start)] = record
        if best is None or criterion(record) < best[0]:
            best = (criterion(record), start, name, packed)
    _, start, name, packed = best
    plan = directory(q, start)
    files = {arm: export(gg, q, plan, name, packed[arm], arm) for arm in ARMS}
    if cfg != config() or checksum(parent) != cfg["source"]:
        raise ValueError("Source changed")
    data = {"start": start, "metrics": metrics, "files": files}
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print(
        "Verified",
        start,
        PARAMETERS,
        files["repair"]["bytes"],
        metrics[str(start)]["repair"]["check"],
    )


if __name__ == "__main__":
    run()
