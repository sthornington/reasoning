"""Refit one selector while conserving the pre-transfer scores on answer tokens."""

import itertools
import math
from pathlib import Path

import dense_three_prefix_trace as capture
from binding_portable import checksum
from width_study import read

key, ROOT = capture.key, capture.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "keys.json"
BASE, RESET = key.BASE, key.RESET
PLAIN, PAIR, CONTROL = EDITS = ("answer", "paired", "prompt")
ORDER = (BASE, *EDITS, RESET)
PARENTS = {PLAIN: key.PLAIN, PAIR: key.PAIR, CONTROL: key.PLAIN}
PENALTY = 64


def config():
    return {
        "source": checksum(SCRIPT),
        "trace": checksum(capture.SCRIPT),
        "prefix": read(capture.READY)["digest"],
        "before": read(key.READY)["digest"],
        "parent": key.config()["parent"],
        "parents": PARENTS,
        "penalty": PENALTY,
    }


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown prefix treatment")
    return ROOT / (arm + ".bin") if arm in EDITS else key.path(BASE)


def conserve(gram, before, original, anchors, strength=PENALTY):
    """Keep the prior fit in the prompt metric, penalizing drift on anchors."""
    import numpy as np

    n = len(original)
    if (
        gram.shape != (n, n)
        or before.shape != (n,)
        or original.shape != (n,)
        or anchors.ndim != 2
        or not len(anchors)
        or anchors.shape[1] != n
        or not np.isfinite(strength)
        or strength <= 0
    ):
        raise ValueError("Mismatched prefix states")
    cov = strength * (anchors.T @ anchors)
    result = before + np.linalg.solve(gram + cov, cov @ (original - before))
    out = result.astype("<f4")
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite selector")
    return out


def measure(scores, tail, offsets, positions):
    """Initial choice, correct with four supplied tokens, and displacements."""
    import numpy as np

    if (
        tail.shape != (len(positions), capture.PREFIX)
        or len(offsets) != len(positions) + 1
    ):
        raise ValueError("Invalid prefix alignment")
    winners = np.array(
        [a + scores[a:b].argmax() for a, b in itertools.pairwise(offsets)]
    )
    right = winners == positions[np.arange(len(winners)), np.arange(len(winners)) % 3]
    moved = tail.max(axis=1) > scores[winners]
    return [
        int(right.sum()),
        int(right.reshape(-1, 3).all(axis=1).sum()),
        int(moved.sum()),
        int((moved & right).sum()),
    ]


def checked(file=READY):
    cfg = config()
    doc = key.t.j.c.load(file, cfg)
    raw = path(BASE).read_bytes()
    a, b = key.donor.bounds(raw)
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["metrics"]) != {BASE, key.PLAIN, key.PAIR, *EDITS}
        or len(
            set(doc["files"].values())
            | {cfg["parent"], *key.checked()["files"].values()}
        )
        != 7
    ):
        raise ValueError("Missing treatment or control")
    for arm, sha in doc["files"].items():
        data = path(arm).read_bytes()
        if checksum(path(arm)) != sha or key.donor.pack(raw, data[a:b]) != data:
            raise ValueError("Unexpected selector contents")
    for initial, triples, moved, lost, drift in doc["metrics"].values():
        if not (
            0 <= triples * 3 <= initial <= 216
            and 0 <= lost <= min(moved, initial)
            and initial + moved - lost <= 216
            and drift >= 0
            and math.isfinite(drift)
        ):
            raise ValueError("Invalid development results")
    return doc


def run():
    if READY.exists():
        return checked()
    import numpy as np

    cfg = config()
    key.checked()
    seq = key.trace.inputs()
    offsets, positions = key.sites(seq)
    x = key.states(key.trace.stage(), seq)
    suffix = np.fromfile(capture.checked(), dtype="<f2").reshape(-1, key.donor.W)
    anchors = key.t.f.gate.normalize(suffix.astype(float))
    control = x[(offsets[1:, None] + np.arange(-capture.PREFIX, 0)).ravel()]
    if control.shape != anchors.shape:
        raise ValueError("Unbalanced control")
    data = path(BASE).read_bytes()
    a, b = key.donor.bounds(data)

    def load(p):
        return np.frombuffer(p.read_bytes()[a:b], dtype="<f4").astype(float)

    weights = {name: load(key.path(name)) for name in (BASE, key.PLAIN, key.PAIR)}
    gram = x.T @ x
    gram.flat[:: len(weights[BASE]) + 1] += key.RIDGE
    shift = key.center(x[positions]).reshape(-1, key.donor.W)
    files = {}
    for arm in EDITS:
        h = gram if arm != PAIR else gram + key.WEIGHT * (shift.T @ shift)
        fit = conserve(
            h,
            weights[PARENTS[arm]],
            weights[BASE],
            control if arm == CONTROL else anchors,
        )
        path(arm).write_bytes(key.donor.pack(data, fit.tobytes()))
        files[arm] = checksum(path(arm))
        weights[arm] = load(path(arm))
    results = {}
    for name, w in weights.items():
        tail = anchors @ w
        movement = measure(
            x @ w, tail.reshape(len(seq), capture.PREFIX), offsets, positions
        )
        drift = float(np.sqrt(np.mean((tail - anchors @ weights[BASE]) ** 2)))
        results[name] = [*movement, drift]
    key.t.j.c.save(READY, cfg, {"files": files, "metrics": results}, checked)
    print("Verified prefix fits", results, flush=True)


def job():
    from campaign import Work

    return Work(
        "selector-prefix-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--prefix-fit"),
        (capture.READY, key.READY, key.trace.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
