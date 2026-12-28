"""Physically remove entire packed FFN blocks, preserving all surviving codes."""

import fcntl
import hashlib
import math

import held_sources as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

o = h.order
f = o.f
BASE = o.s.p.BASE / "smaller"
DONE = BASE / "built.json"
SOURCE = h.LEAD
BLOCK = 256
COUNT = f.PAD // BLOCK
KEEP = 24
WIDTH = KEEP * BLOCK
ROWS = 64
SEED = 745319
KEYS = {
    "cut-joint": "Joint contributions",
    "cut-isolated": "Isolated contributions",
    "cut-energy": "Activation energy",
}
CONTROLS = {"cut-before": "Joint, original order", "cut-after": "Joint, sort all"}
ALL = {**KEYS, **CONTROLS}
EXTRA_DONE = BASE / "ordered-files.json"


def marker(k):
    return EXTRA_DONE if k in CONTROLS else DONE


SAVED = (f.PAD - WIDTH) * 3 * f.HIDDEN * f.N
BYTES = (COUNT - KEEP) * f.N * f.HIDDEN * (2 * 144 + f.BLOCK_BYTES)


def path(k):
    if k not in ALL:
        raise ValueError("Invalid packed deletion")
    return o.t.FOLDER / (k + ".gguf")


def spec():
    info = o.checked(SOURCE)
    return {
        "version": 1,
        "source": info["source"],
        "parent": info["sha256"],
        "calibration": o.t.spec()["calibration"],
        "lineage": o.t.spec()["lineage"],
        "parameters": info["parameters"] - SAVED,
        "bytes": info["bytes"] - BYTES,
        "seed": SEED,
        "rows": ROWS,
        "width": WIDTH,
        "block": BLOCK,
    }


def matrix(w, gram, block):
    """Inner products of each pair of group outputs over calibration activations."""
    import numpy as np

    rows, width = w.shape
    n = width // block
    if not rows or width % block or gram.shape != (width, width):
        raise ValueError("Invalid activation covariance")
    weights = w.reshape(rows, n, block).transpose(1, 0, 2)
    cross = weights @ gram.reshape(n, block, width)
    result = (
        np.einsum("irjk,jrk->ij", cross.reshape(n, rows, n, block), weights, dtype="f8")
        / rows
    )
    if not np.isfinite(result).all() or not np.allclose(
        result, result.T, atol=2e-6, rtol=1e-4
    ):
        raise ValueError("Inconsistent group products")
    return (result + result.T) / 2


def cost(q, removed):
    import numpy as np

    return float(q[np.ix_(removed, removed)].sum())


def choose(q, remove, *, padded=True):
    """Greedy removal then single swaps. Optionally force removal of the block containing padding."""
    import numpy as np

    n = len(q)
    if not 1 <= remove < n or q.shape != (n, n) or not np.isfinite(q).all():
        raise ValueError("Invalid block selection")
    discard = [n - 1] if padded else []
    while len(discard) < remove:
        gain = q.diagonal() + 2 * q[:, discard].sum(1)
        discard.append(
            min((i for i in range(n) if i not in discard), key=lambda i: (gain[i], i))
        )
    while True:
        best = cost(q, discard)
        proposal = None
        for a in sorted(discard[int(padded) :]):
            rest = [i for i in discard if i != a]
            gain = q.diagonal() + 2 * q[:, rest].sum(1)
            b = min(
                (i for i in range(n) if i not in discard), key=lambda i: (gain[i], i)
            )
            change = [*rest, b]
            value = cost(q, change)
            if value < best - 1e-12:
                best, proposal = value, change
        if proposal is None:
            return sorted(discard)
        discard = proposal


def rank(energy, train, validation, keep):
    import numpy as np

    n = len(energy)
    plans = {
        "cut-joint": choose(train, n - keep),
        "cut-isolated": choose(np.diag(train.diagonal()), n - keep),
        "cut-energy": choose(np.diag(energy), n - keep),
    }
    result = {}
    for k, removed in plans.items():
        result[k] = {
            "drop": removed,
            "fit": cost(train, removed) / float(train.sum()),
            "check": cost(validation, removed) / float(validation.sum()),
        }
    return result


def assess(g, book, layer, channels, sorted_layers):
    import numpy as np
    import torch

    loc = f.GRAMS / f"{layer}.pt"
    if checksum(loc) != f.verified("pad")["layers"][layer]["calibration"]:
        raise ValueError("Changed calibration")
    gram = torch.load(loc, weights_only=True, mmap=True).numpy()
    energy = gram.diagonal()[channels]
    if layer in sorted_layers:
        order = o.t.orders(energy, layer)["energy"]
        if (
            hashlib.sha256(order.tobytes()).hexdigest()
            != o.t.checked("energy")["layers"][layer]["order"]
        ):
            raise ValueError("Wrong source order")
        channels = channels[order]
    ids = np.pad(channels, (0, f.EXTRA), mode="edge")
    covariance = gram[np.ix_(ids, ids)]
    # The padded channels have no signal. Their block must be removed in all arms.
    covariance[f.WIDTH :] = 0
    covariance[:, f.WIDTH :] = 0
    diag = covariance.diagonal().reshape(COUNT, BLOCK).sum(1, dtype="f8")
    sample = np.random.default_rng(SEED + layer).permutation(f.HIDDEN)[: 2 * ROWS]
    down = book[f.o.names(layer)[2]]
    values = g.dequantize(down.data.reshape(f.HIDDEN, -1)[sample], down.tensor_type)
    if np.any(values[:, f.WIDTH :]):
        raise ValueError("Unexpected activations in padding")
    train, check = [matrix(w, covariance, BLOCK) for w in np.split(values, 2)]
    result = rank(diag, train, check, KEEP)
    for study in (train, check):
        if not study.sum() > 0 or np.linalg.eigvalsh(study).min() < -1e-6:
            raise ValueError("Nonpositive activation covariance")
    return result


def validate(records):
    if len(records) != f.N:
        raise ValueError("Incomplete layer plans")
    for record in records:
        if set(record) != set(KEYS):
            raise ValueError("Incomplete comparisons")
        for item in record.values():
            ids = item["drop"]
            if (
                ids != sorted(set(ids))
                or len(ids) != COUNT - KEEP
                or ids[-1] != COUNT - 1
                or ids[0] < 0
                or not all(
                    math.isfinite(item[k]) and item[k] >= 0 for k in ("fit", "check")
                )
            ):
                raise ValueError("Invalid deletion plan")


def select_tensor(t, layer, removed, count=COUNT):
    import numpy as np

    keep = [i for i in range(count) if i not in removed]
    if t.name == f.o.names(layer)[2]:
        if int(t.tensor_type) != f.Q3:
            raise ValueError("Different down encoding")
        x = t.data.reshape(f.HIDDEN, count, f.BLOCK_BYTES)
        return np.ascontiguousarray(x[:, keep])
    if t.name not in f.o.names(layer)[:2] or t.tensor_type.name != "Q4_K":
        raise ValueError("Unsupported feed-forward tensor")
    x = t.data.reshape(count, BLOCK, -1)
    return np.ascontiguousarray(x[keep])


def export(g, parent, cfg, records, k, *, count=COUNT, keep=KEEP, destination=None):
    import numpy as np

    file = path(k) if destination is None else destination
    variable = not isinstance(keep, int)
    sizes = list(keep) if variable else [keep] * f.N
    if (
        len(records) != f.N
        or len(sizes) != f.N
        or any(not 0 < n <= count for n in sizes)
        or not variable
        and keep == count
    ):
        raise ValueError("Invalid stage width")
    for rec, size in zip(records, sizes, strict=True):
        drop = rec[k]["drop"]
        if (
            len(set(drop)) != count - size
            or sorted(set(drop)) != drop
            or not set(drop) <= set(range(count))
        ):
            raise ValueError("Invalid group selection")
    widths = [n * BLOCK for n in sizes]
    header, offsets = f.resized_directory(
        parent,
        count * BLOCK,
        widths if variable else widths[0],
        ("Q3_K",),
        cfg["bytes"],
    )
    targets = {name: i for i in range(f.N) for name in f.o.names(i)}
    tmp = file.with_suffix(".partial")
    with tmp.open("wb") as out:
        out.write(header)
        for t in parent.tensors:
            layer = targets.get(t.name)
            data = (
                t.data
                if layer is None
                else select_tensor(t, layer, records[layer][k]["drop"], count)
            )
            f.write_at(out, offsets, t.name, data)
    new = g.GGUFReader(str(tmp))
    if (
        bytes(new.data[: new.data_offset]) != header
        or tmp.stat().st_size != cfg["bytes"] + len(header) - parent.data_offset
        or sum(int(t.n_elements) for t in new.tensors) != cfg["parameters"]
        or (
            variable
            and list(new.fields["mistral3.feed_forward_length"].contents()) != widths
        )
    ):
        raise ValueError("Unexpected deployment size")
    for t, a in zip(parent.tensors, new.tensors, strict=True):
        if a.name != t.name or a.tensor_type != t.tensor_type:
            raise ValueError("Altered weight encoding")
        layer = targets.get(t.name)
        if layer is None:
            correct = np.array_equal(a.data, t.data)
        else:
            # Reverse the physical gather by reading every original survivor individually.
            down = t.name == f.o.names(layer)[2]
            x, y = (
                v.data.reshape(f.HIDDEN, n, f.BLOCK_BYTES).transpose(1, 0, 2)
                if down
                else v.data.reshape(n, BLOCK, -1)
                for v, n in ((t, count), (a, sizes[layer]))
            )
            ids = [i for i in range(count) if i not in records[layer][k]["drop"]]
            correct = all(np.array_equal(x[i], z) for i, z in zip(ids, y, strict=True))
        if not correct:
            raise ValueError("Changed survivor")
    sha = checksum(tmp)
    if file.exists() and checksum(file) != sha:
        raise ValueError("Inconsistent physical removal")
    tmp.replace(file)
    write(
        file.with_suffix(".json"),
        {
            **cfg,
            "bytes": file.stat().st_size,
            "format": k,
            "sha256": sha,
            "plan": digest(records),
        },
    )
    return sha


def checked(k):
    if k in CONTROLS:
        import paired_files

        return paired_files.checked(k)
    data = read(DONE)
    cfg = spec()
    validate(data["records"])
    info = read(path(k).with_suffix(".json"))
    if (
        data["config"] != cfg
        or info
        != {
            **cfg,
            "format": k,
            "sha256": data["files"][k],
            "plan": digest(data["records"]),
        }
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Different packed model")
    return info


def run():
    import torch

    cfg = spec()
    g = f.o.tensors.library()
    source = o.path(SOURCE)
    if checksum(source) != cfg["parent"] or checksum(f.LINEAGE) != cfg["lineage"]:
        raise ValueError("Wrong source layout")
    parent = g.GGUFReader(str(source))
    book = f.o.table(parent)
    channels = torch.load(f.LINEAGE, weights_only=True).numpy()
    layers = o.checked(SOURCE)["sorted_layers"]
    records = []
    for i in range(f.N):
        file = BASE / f"map-{i}.json"
        if not file.exists():
            row = assess(g, book, i, channels[i], layers)
            write(file, {"spec": cfg, "index": i, "row": row, "digest": digest(row)})
        info = read(file)
        if (
            info["spec"] != cfg
            or info["index"] != i
            or info["digest"] != digest(info["row"])
        ):
            raise ValueError("Stale layer map")
        records.append(info["row"])
        print("Mapped", i + 1, flush=True)
    validate(records)
    files = {}
    for k in KEYS:
        files[k] = export(g, parent, cfg, records, k)
        print("Verified", k, flush=True)
    if checksum(source) != cfg["parent"]:
        raise ValueError("Changed reference")
    write(DONE, {"config": cfg, "records": records, "files": files})


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True, parents=True)
    with (BASE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.exists():
            run()
        for k in KEYS:
            checked(k)
