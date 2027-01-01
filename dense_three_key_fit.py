"""Distill record addressing through a single row with matched request contrasts."""

import itertools
import math
from pathlib import Path

import dense_three_binding_fit as donor
import dense_three_key_trace as trace
from binding_portable import checksum
from width_study import read

probe, t = trace.probe, trace.t
SCRIPT = Path(__file__)
ROOT = trace.ROOT
READY = ROOT / "keys.json"
BASE, PLAIN, PAIR, WRONG, RESET = ORDER = (
    "matched",
    "ordinary",
    "contrast",
    "rotated",
    "restore",
)
EDITS = ORDER[1:-1]
RIDGE = 0.01
WEIGHT = 64


def config():
    return {
        "driver": checksum(SCRIPT),
        "capture": checksum(trace.SCRIPT),
        "source": checksum(donor.SCRIPT),
        "states": [read(p)["digest"] for p in (trace.source.READY, trace.READY)],
        "parent": probe.parent.checked()["files"][probe.parent.BOTH],
        "ridge": RIDGE,
        "weight": WEIGHT,
    }


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown selector edit")
    if arm in (BASE, RESET):
        return probe.parent.path(probe.parent.BOTH)
    return ROOT / (arm + ".bin")


def states(stage, seq):
    import numpy as np

    source = stage.checked()
    i = stage.LAYERS.index(12)
    a = np.empty((sum(map(len, seq)), donor.W))
    start = 0
    for row, (offset, _) in zip(seq, stage.spans(seq), strict=True):
        block = np.memmap(
            source,
            dtype="<f2",
            mode="r",
            offset=offset,
            shape=(len(stage.LAYERS), len(row), donor.W),
        )
        a[start : start + len(row)] = t.f.gate.normalize(block[i].astype(float))
        start += len(row)
    return a


def sites(seq):
    import numpy as np

    starts = np.r_[0, np.cumsum(list(map(len, seq)))]
    where = np.array([[run[0] for run in trace.source.data.positions(q)] for q in seq])
    return starts, where + starts[:-1, None]


def center(a):
    if a.ndim < 2 or a.shape[0] % 3 or a.shape[1] != 3:
        raise ValueError("Non-triplet")
    z = a.reshape(-1, 3, *a.shape[1:])
    return z - z.mean(axis=1, keepdims=True)


def learn(x, target, old, indices, ridge=RIDGE, weight=WEIGHT):
    import numpy as np

    if (
        x.ndim != 2
        or old.shape != (x.shape[1],)
        or target.shape != (len(x),)
        or ridge <= 0
        or weight <= 0
        or indices.ndim != 2
        or indices.shape[1] != 3
        or len(indices) % 3
        or len(np.unique(indices)) != indices.size
        or indices.min() < 0
        or indices.max() >= len(x)
    ):
        raise ValueError("Misaligned addressing data")
    gram = x.T @ x
    gram.flat[:: len(old) + 1] += ridge
    rhs = x.T @ (target - x @ old)
    plain = old + np.linalg.solve(gram, rhs)
    shift = center(x[indices]).reshape(-1, len(old))
    change = center(target[indices])
    goals = np.column_stack([change.ravel(), np.roll(change, 1, axis=1).ravel()])
    delta = np.linalg.solve(
        gram + weight * (shift.T @ shift),
        rhs[:, None] + weight * shift.T @ (goals - (shift @ old)[:, None]),
    )
    weights = np.column_stack((plain, old[:, None] + delta)).astype("<f4").T
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite key")
    return dict(zip(EDITS, weights, strict=True))


def metrics(scores, target, offsets, indices):
    import numpy as np

    correct = np.array(
        [
            a + scores[a:b].argmax() == indices[i, i % 3]
            for i, (a, b) in enumerate(itertools.pairwise(offsets))
        ]
    )
    return [
        int(correct.sum()),
        int(correct.reshape(-1, 3).all(axis=1).sum()),
        float(np.sqrt(np.mean((scores - target) ** 2))),
        float(np.sqrt(np.mean(center((scores - target)[indices]) ** 2))),
    ]


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    data = path(BASE).read_bytes()
    a, b = donor.bounds(data)
    if (
        set(doc["files"]) != set(EDITS)
        or len({cfg["parent"], *doc["files"].values()}) != 4
        or set(doc["metrics"]) != {*EDITS, BASE, "joint"}
    ):
        raise ValueError("Missing control")
    for arm, sha in doc["files"].items():
        raw = path(arm).read_bytes()
        if checksum(path(arm)) != sha or donor.pack(data, raw[a:b]) != raw:
            raise ValueError("Wrong projection")
    for good, triples, error, contrast in doc["metrics"].values():
        if not (
            0 <= triples * 3 <= good <= 216
            and all(v >= 0 and math.isfinite(v) for v in (error, contrast))
        ):
            raise ValueError("Bad score")
    return doc


def run():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    raw = path(BASE).read_bytes()
    a, b = donor.bounds(raw)
    if raw[a:b] != probe.parent.original().read_bytes()[a:b]:
        raise ValueError("The two original selectors must be identical")
    key = np.frombuffer(raw[a:b], dtype="<f4").astype(float)
    seq = trace.inputs()
    offsets, indices = sites(seq)
    target = states(trace.source.stage(), seq) @ key
    x = states(trace.stage(), seq)
    print("Reopened paired training states", x.shape, flush=True)
    results = {
        "joint": metrics(target, target, offsets, indices),
        BASE: metrics(x @ key, target, offsets, indices),
    }
    files = {}
    for arm, edit in learn(x, target, key, indices).items():
        path(arm).write_bytes(donor.pack(raw, edit.tobytes()))
        files[arm] = checksum(path(arm))
        actual = np.frombuffer(path(arm).read_bytes()[a:b], dtype="<f4")
        results[arm] = metrics(x @ actual, target, offsets, indices)
    t.j.c.save(READY, cfg, {"metrics": results, "files": files}, checked)
    print("Verified single-row transfer", results, flush=True)


def job():
    from campaign import Work

    return Work(
        "key-transfer-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--key-transfer"),
        (trace.READY, trace.source.READY, probe.parent.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
