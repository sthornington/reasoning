"""Fit direction projections only on calibration states and teacher changes."""

import math
import struct
import sys
from pathlib import Path

import dense_three_contrast_capture as cap
import dense_three_contrast_teacher as teacher
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
panel = cap.panel
ROOT = panel.ROOT / "fit"
CUTS = cap.f.f.CUTS
INTENT, DIRECT, LABELS, SWAP, WORD = METHODS = (
    "intent",
    "difference",
    "labels",
    "exchange",
    "word",
)
RIDGE = 0.1


def marker(c):
    if c not in CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


def path(c, a):
    if a not in METHODS:
        raise ValueError("Unknown treatment")
    return ROOT / (c + "-" + a + ".f32")


def config(c):
    return {
        "script": checksum(SCRIPT),
        "activations": read(cap.marker(c))["digest"],
        "teacher": read(teacher.SOFT)["digest"],
        "panel": read(panel.READY)["digest"],
        "ridge": RIDGE,
    }


def contrast(gap):
    import numpy as np

    if gap.ndim != 1 or not len(gap) or len(gap) % 4 or not np.isfinite(gap).all():
        raise ValueError("Missing log odds")
    first = np.tanh((gap[1::2] - gap[::2]) / 4).reshape(-1, 2)
    return np.repeat((first - first.mean(axis=1, keepdims=True)).ravel(), 2)


def targets(qs, items):
    import numpy as np

    n = len(qs)
    if len(items) != 2 * n or n % 4:
        raise ValueError("Unmatched scores")
    gap = np.array([r[4] - r[5] for r in items])
    direct = contrast(gap[:n])
    intent = contrast(gap[n:])
    hard = np.asarray([1.0 if q["side"] == 0 else -1.0 for q in qs])
    control = intent * np.asarray([-1 if q["word"] % 2 else 1 for q in qs])
    if not np.array_equal(hard.reshape(-1, 4), np.tile([1, 1, -1, -1], (n // 4, 1))):
        raise ValueError("Unbalanced direction order")
    return {INTENT: intent, DIRECT: direct, LABELS: hard, SWAP: control, WORD: intent}


def solve(x, y):
    import numpy as np

    if (
        x.ndim != 2
        or x.shape[0] != len(y)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid training set")
    x = x.astype(float)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.001)
    z = (x - mean) / scale
    w = (
        np.linalg.solve(z.T @ z / len(y) + RIDGE * np.eye(z.shape[1]), z.T @ y / len(y))
        / scale
    )
    return np.r_[w, y.mean() - mean @ w].astype("<f4")


def dimensions(a):
    return (176 if a == WORD else cap.D) + 1


def checked(c, file=None):
    doc = panel.STORE.load(file or marker(c), config(c))
    if doc["files"] != {a: checksum(path(c, a)) for a in METHODS} or set(
        doc["fit"]
    ) != set(METHODS):
        raise ValueError("Changed direction coefficients")
    for a in METHODS:
        vals = struct.unpack("<" + str(dimensions(a)) + "f", path(c, a).read_bytes())
        if not all(map(math.isfinite, vals)) or not any(vals):
            raise ValueError("Degenerate projection")
        cap.f.f.prior.a.ensure_bounds(doc["fit"][a], [panel.N] * 3)
    cap.f.f.prior.a.ensure_bounds(
        doc["positions"], [panel.N, panel.N // 2, panel.N // 2, panel.N]
    )
    return doc


def run(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    x = np.fromfile(cap.checked(c), dtype="<f4", count=panel.N * (cap.D + 2)).reshape(
        panel.N, -1
    )
    pos = x[:, -2]
    actual = np.array(panel.checked()["cutoff"])
    same = pos[::2] == pos[1::2]
    states = x[:, : cap.D]
    moved = np.abs(states[::2] - states[1::2]).max(axis=1) > 1e-6
    targets_by_arm = targets(panel.examples(), teacher.checked(True))
    gold = targets_by_arm[LABELS]
    doc = {
        "positions": [
            int((pos == actual).sum()),
            int(same.sum()),
            int((same & moved).sum()),
            int((gold * x[:, -1] > 0).sum()),
        ],
        "fit": {},
    }
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, t in targets_by_arm.items():
        u = states[:, : dimensions(a) - 1].astype(float)
        w = solve(u, t)
        file = path(c, a)
        file.write_bytes(w.tobytes())
        w = np.fromfile(file, dtype="<f4")
        score = u @ w[:-1] + w[-1]
        doc["fit"][a] = [
            int((t * gold > 0).sum()),
            int((t == 0).sum()),
            int((score * gold > 0).sum()),
        ]
    doc["files"] = {a: checksum(path(c, a)) for a in METHODS}
    if cfg != config(c):
        raise ValueError("Changed fit inputs")
    panel.STORE.save(marker(c), cfg, doc, lambda v: checked(c, v))
    print("Direction calibration", c, doc["positions"], doc["fit"], flush=True)


def job(c):
    from campaign import Work

    return Work(
        "condition-rule-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--condition-fit", c),
        (cap.marker(c), teacher.REF),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
