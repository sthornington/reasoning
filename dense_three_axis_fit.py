"""Learn a common update direction orthogonal to every training record start."""

import math
from itertools import pairwise
from pathlib import Path

import dense_three_prefix_fit as prior
from binding_portable import checksum
from width_study import read

key, capture = prior.key, prior.capture
SCRIPT = Path(__file__)
ROOT = prior.ROOT / "axis"
READY = ROOT / "keys.json"
BASE, RESET = prior.BASE, prior.RESET
ORDINARY, CONTRAST, REVERSE = EDITS = ("single", "centered", "opposite")
PARENTS = {ORDINARY: key.PLAIN, CONTRAST: key.PAIR, REVERSE: key.PLAIN}
ORDER = (BASE, *EDITS, RESET)
GAP = 1.0


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(prior.SCRIPT),
        "capture": read(capture.READY)["digest"],
        "training": read(key.READY)["digest"],
        "parent": key.config()["parent"],
        "parents": PARENTS,
        "margin": GAP,
        "ridge": key.RIDGE,
    }


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown treatment")
    return ROOT / (arm + ".bin") if arm in EDITS else key.path(BASE)


def direction(x, keep, tail, ridge=key.RIDGE):
    """Return H-inverse mean with all protected responses projected out."""
    import numpy as np

    if (
        x.ndim != 2
        or keep.ndim != 2
        or tail.ndim != 2
        or ridge <= 0
        or not 0 < len(keep) < x.shape[1]
        or not len(tail)
        or x.shape[1] != keep.shape[1]
        or x.shape[1] != tail.shape[1]
    ):
        raise ValueError("Incompatible protected subspace")
    gram = x.T @ x
    gram.flat[:: x.shape[1] + 1] += ridge
    solution = np.linalg.solve(gram, np.column_stack([tail.mean(0), keep.T]))
    v, basis = solution[:, 0], solution[:, 1:]
    v = v - basis @ np.linalg.solve(keep @ basis, keep @ v)
    if (
        not np.isfinite(v).all()
        or np.max(np.abs(keep @ v)) > 1e-7
        or np.min(tail @ v) <= 0
    ):
        raise ValueError("No verified common suppression direction")
    return v


def scale(v, w, tail, winners, gap=GAP):
    import numpy as np

    sensitivity = tail @ v
    if (
        len(tail) != len(winners) * capture.PREFIX
        or np.any(sensitivity <= 0)
        or gap <= 0
    ):
        raise ValueError("Unmatched answer states")
    adjustment = (tail @ w + gap - np.repeat(winners, capture.PREFIX)) / sensitivity
    size = float(np.max(adjustment))
    if not math.isfinite(size) or size <= 0:
        raise ValueError("No competition to correct")
    return size


def checked(file=READY):
    doc = key.t.j.c.load(file, config())
    raw = path(BASE).read_bytes()
    a, b = key.donor.bounds(raw)
    if (
        set(doc["metrics"]) != set(EDITS)
        or set(doc["files"]) != set(EDITS)
        or len(
            set(doc["files"].values())
            | {checksum(path(BASE)), *key.checked()["files"].values()}
        )
        != 7
    ):
        raise ValueError("Missing matched condition")
    for arm in EDITS:
        p = path(arm)
        data = p.read_bytes()
        if checksum(p) != doc["files"][arm] or key.donor.pack(raw, data[a:b]) != data:
            raise ValueError("Changed bytes outside the selector")
        size, err, rms, changed, right, triples, moved, lost, gap = doc["metrics"][arm]
        if not (
            all(math.isfinite(k) for k in (size, err, rms, gap))
            and size > 0
            and 0 <= err < 1e-4
            and rms > 0
            and 0 <= changed <= 216
            and 0 <= triples * 3 <= right <= 216
            and 0 <= lost <= min(right, moved)
            and moved + right - lost <= 216
            and (arm == REVERSE or (gap >= GAP - 1e-4 and moved == 0))
        ):
            raise ValueError("Unverified record protection")
    if doc["metrics"][ORDINARY][0] != doc["metrics"][REVERSE][0]:
        raise ValueError("Wrong reverse dose")
    return doc


def run():
    if READY.exists():
        return checked()
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    key.checked()
    seq = key.trace.inputs()
    off, ix = key.sites(seq)
    x = key.states(key.trace.stage(), seq)
    tail = key.t.f.gate.normalize(
        np.fromfile(capture.checked(), dtype="<f2")
        .reshape(-1, x.shape[1])
        .astype(float)
    )
    keep = x[ix.ravel()]
    v = direction(x, keep, tail)
    raw = path(BASE).read_bytes()
    a, b = key.donor.bounds(raw)

    def winners(scores):
        return np.array([i + np.argmax(scores[i:j]) for i, j in pairwise(off)])

    def weights(p):
        return np.frombuffer(p.read_bytes()[a:b], dtype="<f4").astype(float)

    files, metrics = {}, {}
    for arm, parent in PARENTS.items():
        w = weights(key.path(parent))
        before = x @ w
        original = winners(before)
        step = scale(v, w, tail, before[original])
        delta = step if arm == REVERSE else -step
        update = (w + delta * v).astype("<f4")
        path(arm).write_bytes(key.donor.pack(raw, update.tobytes()))
        files[arm] = checksum(path(arm))
        after = weights(path(arm))
        scores = x @ after
        best = winners(scores)
        partial = (tail @ after).reshape(-1, capture.PREFIX)
        metrics[arm] = [
            step,
            float(np.max(np.abs(keep @ (after - w)))),
            float(np.sqrt(np.mean((before - scores) ** 2))),
            int(np.sum(best != original)),
            *prior.measure(scores, partial, off, ix),
            float(np.min(scores[best] - partial.max(axis=1))),
        ]
    key.t.j.c.save(READY, cfg, {"metrics": metrics, "files": files}, checked)
    print("Verified protected input rows", metrics, flush=True)


def job():
    from campaign import Work

    return Work(
        "selector-axis-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--selector-axis"),
        (key.READY, capture.READY, prior.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
