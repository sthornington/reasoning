"""Shrink Peak Joint while preserving a measured head response at fixed cost."""

import math
import random
from itertools import combinations
from pathlib import Path

import dense_budget_pack as small
import dense_curve_rank as rank
import rule_vote_product_write as writer
from binding_portable import checksum
from width_study import read

parts, audit = rank.p, rank.audit
ROOT = parts.rank.ROOT / "physical"
DONE = ROOT / "layouts.json"
STANDARD, JOINT, ORDINARY, CURVE, RANDOM = ARMS = (
    "standard",
    "joint",
    "ordinary",
    "curve",
    "random",
)
SEED = 161219
LARGE = parts.PEAK
SMALL = "peak-16"
FINAL = "blk.25.ffn_"
NAMES = tuple(FINAL + name + ".weight" for name in ("gate", "up", "down"))
COUNT, BLOCK, KEEP = 19, 256, 11


def files(arm):
    if arm not in ARMS:
        raise ValueError("Unknown layout")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".lora.gguf")


def cfg():
    return {
        "study": checksum(Path(__file__)),
        "writer": checksum(Path(writer.__file__)),
        "adapter": checksum(Path("rule_vote_rank.py")),
        "projection": checksum(Path(rank.__file__)),
        "inputs": read(audit.marker(rank.ORIG))["digest"],
        "features": read(parts.marker(rank.ORIG))["digest"],
        "parent": parts.setup(rank.ORIG)[2],
        "plan": read(small.alloc.DONE)["digest"],
        "budget": read(small.DONE)["digest"],
    }


def nested(old, new):
    if len(new) != len(old) or any(len(set(row)) != len(row) for row in (*old, *new)):
        raise ValueError("Invalid allocation")
    return [[src.index(x) for x in dest] for src, dest in zip(old, new, strict=True)]


def losses(columns, target, masks):
    import numpy as np

    if columns.shape != (len(target), masks.shape[1]) or target.ndim != 1:
        raise ValueError("Wrong target shape")
    full = np.column_stack((columns, -target))
    gram = full.T @ full
    choices = np.column_stack((masks, np.ones(len(masks))))
    if not gram[-1, -1] > 0:
        raise ValueError("Empty target")
    loss = np.sum((choices @ gram) * choices, axis=1) / gram[-1, -1]
    if np.min(loss) < -1e-8 or not np.isfinite(loss).all():
        raise ValueError("Invalid score")
    return np.maximum(0, loss)


def design(states, ids, digits, w, curve):
    import numpy as np

    def readout(k):
        x = states["original"][k][ids].astype("d")
        if not curve:
            return x
        return (states["zero"][k][ids].astype("d") - x) + (
            states["double"][k][ids].astype("d") - x
        )

    x = readout("feature").reshape(len(ids), COUNT, BLOCK)
    columns = np.einsum("nbi,dbi->ndb", x, w.reshape(10, COUNT, BLOCK))
    target = (readout("base") + readout("adapter")) @ digits.T
    return columns.reshape(-1, COUNT), target.ravel()


def choose(digits, w, standard):
    import numpy as np

    panel = rank.ORIG
    xs = parts.direct.source(panel).data.checked()
    ids = rank.m.group(xs, 0, "same")
    if len(ids) != 128 or max(ids) >= 192:
        raise ValueError("Unexpected training split")
    states = np.memmap(
        parts.trace(panel), mode="r", dtype=audit.layout(), shape=(parts.N,)
    )
    blocks = list(combinations(range(COUNT), KEEP))
    if len(blocks) != 75582:
        raise ValueError("Changed search")
    masks = np.zeros((len(blocks), COUNT))
    masks[np.arange(len(blocks))[:, None], np.asarray(blocks)] = 1
    ordinary, curve = [
        losses(*design(states, ids, digits, w, k), masks) for k in (False, True)
    ]
    picks = {
        STANDARD: blocks.index(tuple(standard)),
        RANDOM: random.Random(SEED).randrange(len(blocks)),
        ORDINARY: ordinary.argmin(),
        CURVE: curve.argmin(),
        JOINT: (ordinary + curve).argmin(),
    }
    return {
        arm: {"keep": list(blocks[i]), "loss": [float(ordinary[i]), float(curve[i])]}
        for arm, i in picks.items()
    }


def select(t, ids):
    import numpy as np

    if t.tensor_type.name != "Q3_K" or int(t.n_elements) % (parts.HIDDEN * BLOCK):
        raise ValueError("Not a Q3 FFN projection")
    n = int(t.n_elements) // (parts.HIDDEN * BLOCK)
    if ".ffn_down." in t.name:
        raw = t.data.reshape(parts.HIDDEN, n, 110)[:, ids, :]
    elif ".ffn_gate." in t.name or ".ffn_up." in t.name:
        raw = t.data.reshape(n, BLOCK, -1)[ids, :, :]
    else:
        raise ValueError("Unexpected projection")
    return np.ascontiguousarray(raw).tobytes()


def verify_nested(parent, narrow, groups):
    if set(parent) != set(narrow):
        raise ValueError("Different tensors")
    for name, source in parent.items():
        target = narrow[name]
        layer = small.p.section(source)
        data = source.data.tobytes() if layer is None else select(source, groups[layer])
        if data != target.data.tobytes():
            raise ValueError("Non-nested projection " + name)


def sliced(x, ids):
    import numpy as np

    return np.ascontiguousarray(x.reshape(len(x), -1, BLOCK)[:, ids, :]).reshape(
        len(x), -1
    )


def factors(large, compact, groups):
    import numpy as np

    result = {}
    if set(large) != set(compact):
        raise ValueError("Different adapter sites")
    for name, t in large.items():
        key = small.p.section(t)
        if key is None or t.tensor_type.name != "F16":
            raise ValueError("Changed adapter layout")
        if key == 25:
            result[name] = t.data
        else:
            expected = (
                sliced(t.data, groups[key]) if name.endswith("lora_a") else t.data
            )
            if not np.array_equal(expected, compact[name].data):
                raise ValueError("Unmatched earlier adapter " + name)
            result[name] = compact[name].data
    return result


def checked(path=DONE):
    rec = parts.c.load(path, cfg())
    standard = small.checked()[SMALL]
    extra = 28 * (KEEP * BLOCK + parts.HIDDEN)
    if set(rec) != set(ARMS):
        raise ValueError("Missing products")
    for k, v in rec.items():
        base, adapter = files(k)
        if (
            len(v["keep"]) != KEEP
            or sorted(set(v["keep"])) != v["keep"]
            or min(v["keep"]) < 0
            or max(v["keep"]) >= COUNT
            or len(v["loss"]) != 2
            or any(not 0 <= x or not math.isfinite(x) for x in v["loss"])
            or v["parameters"] != standard["parameters"] + extra
            or v["bytes"] != standard["bytes"] + 2 * extra
            or base.stat().st_size + adapter.stat().st_size != v["bytes"]
        ):
            raise ValueError("Changed footprint")
    if rec[STANDARD]["model"] != standard["model"]:
        raise ValueError("Not the standard base")
    return rec


def verify(k):
    rec = checked()[k]
    src, adapter = files(k)
    if checksum(src) != rec["model"] or checksum(adapter) != rec["adapter"]:
        raise ValueError("Deployment modified")
    return rec, (src, adapter)


def build():
    import bit_tensors
    from rule_vote_rank import save_adapter

    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    config = cfg()
    audit.checked(rank.ORIG)
    _, large, _ = parts.setup(rank.ORIG)
    compact, small_paths = small.verify(SMALL)
    plan = small.alloc.checked()
    groups = nested(plan[LARGE]["keep"], plan[SMALL]["keep"])
    gg = bit_tensors.library()

    def table(p):
        return {t.name: t for t in gg.GGUFReader(str(p)).tensors}

    parent, adapter = map(table, large)
    narrow, low = map(table, small_paths)
    verify_nested(parent, narrow, groups)
    matrices = factors(adapter, low, groups)
    choices = choose(*rank.projection(gg, *large), groups[-1])
    for arm in ARMS:
        rec = choices[arm]
        base, side = files(arm)
        changes = {
            int(narrow[name].data_offset): select(parent[name], rec["keep"])
            for name in NAMES
        }
        if any(
            len(changes[int(narrow[name].data_offset)]) != narrow[name].n_bytes
            for name in NAMES
        ):
            raise ValueError("Incorrect edited extent")
        sha = writer.copy_changed(small_paths[0], base, changes)
        key = audit.KEY + "a"
        save_adapter(
            gg,
            side,
            {**matrices, key: sliced(matrices[key], rec["keep"])},
            len(matrices),
        )
        out = table(base)
        if any(
            out[k].data.tobytes() != changes[int(narrow[k].data_offset)] for k in NAMES
        ):
            raise ValueError("Changed surviving codes")
        params = sum(int(t.n_elements) for t in (*out.values(), *table(side).values()))
        rec.update(
            model=sha,
            adapter=checksum(side),
            parameters=params,
            bytes=base.stat().st_size + side.stat().st_size,
        )
        if params != compact["parameters"] + 28 * (KEEP * BLOCK + parts.HIDDEN):
            raise ValueError("Unexpected parameter count")
        print("Reloaded", arm, rec["loss"], params, rec["bytes"], flush=True)
    parts.c.save(DONE, config, choices, checked)


def job():
    from campaign import Work

    return Work(
        "curve-pack",
        DONE,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--curve-pack"),
        (audit.marker(rank.ORIG), small.DONE, small.alloc.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
