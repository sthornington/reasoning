"""Remove record preferences that persist when only the requested subject changes."""

import math
import random
from pathlib import Path

import dense_three_binding_trace as trace
from binding_portable import checksum
from width_study import read

d, t = trace.data, trace.t
span = d.prev.edit
ROOT = d.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "weights.json"
PRIOR, BASE, PLAIN, CLEAN, REVERSE, SHUFFLE, RESET = ORDER = (
    "prior",
    "joint",
    "plain",
    "remove",
    "add",
    "permuted",
    "restore",
)
W = t.e.W
RIDGE = 0.0001
SEED = 177436


def config():
    return {
        "driver": checksum(SCRIPT),
        "model": span.config()["old"]["model"],
        "parent": read(span.READY)["digest"],
        "original": read(t.f.trace.READY)["digest"],
        "features": read(trace.READY)["digest"],
        "penalty": RIDGE,
        "seed": SEED,
    }


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown selector")
    if arm == PRIOR:
        return span.path(span.BASE)
    if arm in (BASE, RESET):
        return span.path(span.BOTH)
    return ROOT / (arm + ".bin")


def bounds(parent):
    head, _, _ = d.d.refit.boundaries(parent)
    start = head + t.e.HEADER.size
    return start, start + 4 * W


def pack(parent, raw):
    a, b = bounds(parent)
    if len(raw) != b - a:
        raise ValueError("Wrong selector size")
    return parent[:a] + raw + parent[b:]


def permutation(n):
    order = list(range(n))
    random.Random(SEED).shuffle(order)
    return order


def nuisance(states):
    # Each group changes the requested name only. Center across the three
    # records, then average across the three requests for those same records.
    if states.ndim != 3 or states.shape[0] % 3 or states.shape[1] != 3:
        raise ValueError("Expected complete matched triples")
    u = states.reshape(-1, 3, 3, states.shape[-1]).astype(float)
    return (
        (u - u.mean(axis=2, keepdims=True)).mean(axis=1).reshape(-1, states.shape[-1])
    )


def edits(key, states):
    import numpy as np

    a = nuisance(states)
    w = key.astype(float)
    gram = a @ a.T
    gram.flat[:: len(a) + 1] += RIDGE
    part = a.T @ np.linalg.solve(gram, a @ w)
    return {
        PLAIN: w,
        CLEAN: w - part,
        REVERSE: w + part,
        SHUFFLE: w - part[permutation(len(w))],
    }


def training():
    import numpy as np

    old = t.f.trace
    match = trace.stage()
    groups = (
        (old, old.pairs.checked()[:72], lambda seq: t.f.p.card_positions(seq)[:3]),
        (match, trace.training(), d.positions),
    )
    n = 72 + d.TRAIN
    m = max(len(q) for _, seq, _ in groups for q in seq)
    x = np.zeros((n, m, W), np.float32)
    lengths, sites = [], []
    for stage, seq, locate in groups:
        source = stage.checked()
        for q, (offset, _) in zip(seq, stage.spans(seq), strict=True):
            z = np.memmap(
                source,
                mode="r",
                dtype="<f2",
                offset=offset,
                shape=(len(stage.LAYERS), len(q), W),
            )
            x[len(lengths), : len(q)] = t.f.gate.normalize(
                z[stage.LAYERS.index(12)].astype(np.float32)
            )
            lengths.append(len(q))
            sites.append([s[0] for s in locate(q)])
    if len(lengths) != n:
        raise ValueError("Missing training contexts")
    return x, np.array(sites), np.array(lengths)


def checked(file=READY):
    doc = t.j.c.load(file, config())
    span.checked()
    parent = path(BASE).read_bytes()
    a, b = bounds(parent)
    active = set(ORDER[:-1])
    if (
        set(doc["files"]) != active
        or len(set(doc["files"].values())) != len(active)
        or set(doc["stats"]) != active - {PRIOR}
    ):
        raise ValueError("Missing condition")
    for arm in active:
        raw = path(arm).read_bytes()
        if len(raw) != len(parent) or checksum(path(arm)) != doc["files"][arm]:
            raise ValueError("Changed file")
        if arm == PRIOR:
            continue
        if raw != pack(parent, raw[a:b]):
            raise ValueError("Weights outside first projection changed")
        total, groups, rms, signal, delta = doc["stats"][arm]
        if not (
            0 <= groups * 3 <= total <= 288
            and rms >= 0
            and delta >= 0
            and all(map(math.isfinite, (rms, signal, delta)))
        ):
            raise ValueError("Invalid score")
    sizes = [doc["stats"][k][-1] for k in (CLEAN, REVERSE, SHUFFLE)]
    if min(sizes) <= 0 or max(sizes) > min(sizes) * 1.00001:
        raise ValueError("Unbalanced control strength")
    return doc


def fit():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    span.checked()
    parent = path(BASE).read_bytes()
    a, b = bounds(parent)
    x, sites, lengths = training()
    ids = np.arange(len(lengths))
    target = sites[ids, ids % 3]
    print("Training examples", len(x), flush=True)
    key = t.f.optimize(x, target, lengths)
    states = x[ids[:, None], sites]
    keys = edits(key, states)
    keys[BASE] = np.frombuffer(parent[a:b], dtype="<f4")
    stats = {}
    for arm in (BASE, PLAIN, CLEAN, REVERSE, SHUFFLE):
        w = keys[arm].astype("<f4")
        if arm != BASE:
            path(arm).write_bytes(pack(parent, w.tobytes()))
        right, groups, _, _ = t.f.evaluate(x, sites, lengths, w, 0)
        scores = states @ w
        diff = scores[ids, ids % 3] - scores.mean(axis=1)
        bias = nuisance(states) @ w
        stats[arm] = [
            right,
            groups,
            float(np.sqrt(np.mean(bias**2))),
            float(diff.mean()),
            float(np.linalg.norm(w - key)),
        ]
        print("Development selector", arm, stats[arm], flush=True)
    files = {arm: checksum(path(arm)) for arm in ORDER[:-1]}
    t.j.c.save(READY, cfg, {"files": files, "stats": stats}, checked)


def job():
    from campaign import Work

    return Work(
        "binding-weights",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--binding-weights"),
        (trace.READY, span.READY, t.f.trace.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
