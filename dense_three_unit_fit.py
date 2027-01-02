"""Factorial repair of threshold selection and interpretation in the existing file."""

import math
import struct
from functools import cache
from pathlib import Path

import dense_three_contrast_fit as solver
import dense_three_unit_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
READY = ROOT / "verified.json"
C, panel = cap.C, cap.panel
BASE, POINTER, OPERATOR, JOINT, INTENT, DIRECT, BARE, REVERSE, RESET = ORDER = (
    "receipt",
    "position",
    "words",
    "joint",
    "intent",
    "answer",
    "bare",
    "reverse",
    "restore",
)
EDITS = ORDER[1:-1]
POLICY = cap.z.h.fit.layout.f.POLICY
W = 2816
D = 176
SIZE = 870288
START = POLICY + 12 + 4 * W
TAIL = SIZE - 4 * 529
COORDS = tuple(START + 4 * (16 * j + 5) for j in range(D))
TEMP = 5.0
PENALTY = 0.001


def head(c, a):
    if c != C or a not in ORDER:
        raise ValueError("Unknown threshold variant")
    return cap.HEAD if a in (BASE, RESET) else ROOT / (a + ".head")


def config():
    return {
        "script": checksum(SCRIPT),
        "capture": checksum(cap.SCRIPT),
        "teacher": checksum(panel.SCRIPT),
        "source": checksum(cap.HEAD),
        "learner": checksum(solver.SCRIPT),
        "views": read(cap.READY)["digest"],
        "targets": read(panel.SOFT)["digest"],
        "temp": TEMP,
        "penalty": PENALTY,
        "ridge": solver.RIDGE,
    }


def subset(raw):
    return b"".join(raw[i : i + 4] for i in COORDS)


def install(raw, key, operator):
    if (
        len(raw) != SIZE
        or len(key) != D * 4
        or len(operator) != 529 * 4
        or struct.unpack_from("<iff", raw, POLICY) != (36, cap.z.h.s.THRESHOLD, 48)
        or START + 3 * 4 * W != cap.z.h.fit.START
        or any(
            not math.isfinite(x) for (x,) in struct.iter_unpack("<f", key + operator)
        )
    ):
        raise ValueError("Invalid comparison layout")
    buf = bytearray(raw)
    for j, i in enumerate(COORDS):
        buf[i : i + 4] = key[4 * j : 4 * j + 4]
    buf[TAIL:] = operator
    return bytes(buf)


def location(x, scores, target):
    # Add a correction to only the 176 sampled dimensions of the 2816-wide key.
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    n, m, d = x.shape
    if (
        not n
        or d != D
        or scores.shape != (n, m)
        or target.shape != (n,)
        or np.any(target < 0)
        or np.any(target >= m)
        or not np.isfinite(x).all()
        or not np.isfinite(scores[np.arange(n), target]).all()
    ):
        raise ValueError("Invalid pointer training")
    mat = np.ascontiguousarray(x.reshape(-1, d), dtype=float)
    rows = np.arange(n)

    def loss(delta):
        logits = (scores + (mat @ delta).reshape(n, m)) * TEMP
        err = (logsumexp(logits, axis=1) - logits[rows, target]).mean()
        prob = softmax(logits, axis=1)
        prob[rows, target] -= 1
        return err + PENALTY * (delta @ delta) / 2, (mat.T @ prob.ravel()) * (
            TEMP / n
        ) + PENALTY * delta

    opt = minimize(
        loss,
        np.zeros(d),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250, "gtol": 1e-7},
    )
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError("Location did not converge")
    return opt.x


def context(x, j):
    import numpy as np

    if (
        x.ndim != 3
        or x.shape[2] != D
        or len(x) != len(j)
        or any(not 0 <= k < x.shape[1] for k in j)
    ):
        raise ValueError("Invalid context index")
    idx = np.arange(len(j))

    def view(offset):
        return x[idx, np.maximum(j - offset, 0)] * (j >= offset)[:, None]

    return np.hstack([view(2), view(1), view(3) / 3 + view(4) / 3 + view(5) / 3])


def decode(features, w):
    return features.astype(float) @ w[:-1].astype(float) + float(w[-1])


def compute():
    import numpy as np

    rows = cap.checked()
    n = cap.TRAIN
    raw = cap.HEAD.read_bytes()
    old = np.frombuffer(subset(raw), dtype="<f4")
    operator = np.frombuffer(raw[TAIL:], dtype="<f4")
    lengths = np.array([r[0] for r in rows])
    x = np.zeros((len(rows), max(lengths), 180), dtype=np.float32)
    for i, r in enumerate(rows):
        x[i, : r[0]] = np.frombuffer(r[-1], dtype="<f4").reshape(r[0], 180)
    valid = np.arange(x.shape[1])[None, :] < lengths[:, None]
    if (
        not np.isfinite(x).all()
        or not np.allclose((x[:, :, 4:] ** 2).sum(2), valid, atol=2e-5)
        or np.any(x[:, :, 0][valid] <= 0)
        or np.any(x[:, :, 0] > 1)
    ):
        raise ValueError("Invalid context normalization")
    base = np.where(valid, x[:, :, 1], -np.inf)
    loc = base.argmax(1)
    before = decode(context(x[:, :, 4:], loc), operator)
    if not np.array_equal(loc, [r[1] for r in rows]) or not np.allclose(
        before, [r[4] for r in rows], atol=2e-5, rtol=1e-5
    ):
        raise ValueError("Offline reconstruction failed")
    target = np.array([r[6][0] for r in rows])
    inp = x[:, :, 4:] * x[:, :, 0:1]
    change = location(inp[:n], base[:n].astype(float), target[:n])
    learned = (old + change).astype("<f4")
    new = (base.astype(float) + inp @ (learned.astype(float) - old)).argmax(1)
    # The intended threshold is labeled only for supervised training.
    # Evaluation always uses the model's predicted position.
    train = context(x[:n, :, 4:], target[:n])
    qs = panel.panel(False)
    # The contrast helper also prepares a sign-shuffled control by wording.
    groups = [{**q, "word": q["alternative"]} for q in qs]
    goals = solver.targets(groups, panel.checked(True))
    y = goals[solver.LABELS]
    bare = np.array([not q["unit"] for q in qs])
    joint = solver.solve(train, y)
    weights = {
        BASE: operator,
        POINTER: operator,
        OPERATOR: joint,
        JOINT: joint,
        INTENT: solver.solve(train, goals[solver.INTENT]),
        DIRECT: solver.solve(train, goals[solver.DIRECT]),
        BARE: solver.solve(train[bare], y[bare]),
        REVERSE: -joint,
    }
    out = {}
    results = {}
    signs = np.array([1 if not q["side"] else -1 for _, q in cap.cases()])
    split = np.arange(len(rows)) >= n
    for a, w in weights.items():
        edited = a not in (BASE, OPERATOR)
        key, j = (learned, new) if edited else (old, loc)
        if a != BASE:
            out[a] = install(raw, key.tobytes(), w.astype("<f4").tobytes())
        scores = decode(context(x[:, :, 4:], j), w)
        counts = []
        for held in (False, True):
            mask = split == held
            good = (scores[mask] * signs[mask] > 0).reshape(-1, 4)
            hit = (j[mask] == target[mask]).reshape(-1, 4)
            counts.append(
                [int(hit.sum()), int(good.sum()), int((hit & good).all(axis=1).sum())]
            )
        results[a] = counts
    agreement = {
        a: int((goals[t] * y > 0).sum())
        for a, t in ((INTENT, solver.INTENT), (DIRECT, solver.DIRECT))
    }
    return out, results, agreement


@cache
def checked(c=C, file=None):
    if c != C:
        raise ValueError("Unknown size")
    doc = cap.STORE.load(file or READY, config())
    raw = cap.HEAD.read_bytes()
    if (
        set(doc["counts"]) != set(ORDER[:-1])
        or doc["files"] != {a: checksum(head(c, a)) for a in EDITS}
        or len(set(doc["files"].values()) | {checksum(cap.HEAD)}) != len(EDITS) + 1
        or set(doc["agreement"]) != {INTENT, DIRECT}
        or any(not 0 <= v <= cap.TRAIN for v in doc["agreement"].values())
    ):
        raise ValueError("Incomplete fit")
    rows = {a: head(c, a).read_bytes() for a in ORDER[:-1]}
    for a, data in rows.items():
        key = subset(rows[BASE if a in (BASE, OPERATOR) else JOINT])
        op = rows[{POINTER: BASE, OPERATOR: JOINT}.get(a, a)][TAIL:]
        if data != install(raw, key, op):
            raise ValueError("Off-target weight change")
        for (loc, sign, both), n in zip(
            doc["counts"][a], (cap.TRAIN, panel.TEST), strict=True
        ):
            if not 0 <= both * 4 <= min(loc, sign) <= max(loc, sign) <= n:
                raise ValueError("Bad calibration count")
    if any(
        x != -y
        for (x,), (y,) in zip(
            *(struct.iter_unpack("<f", rows[a][TAIL:]) for a in (JOINT, REVERSE)),
            strict=True,
        )
    ):
        raise ValueError("Invalid negation control")
    return doc


def run():
    if READY.exists():
        return checked()
    cfg = config()
    files, counts, agreement = compute()
    ROOT.mkdir(exist_ok=True, parents=True)
    for a, raw in files.items():
        head(C, a).write_bytes(raw)
    cap.STORE.save(
        READY,
        cfg,
        {
            "files": {a: checksum(head(C, a)) for a in EDITS},
            "counts": counts,
            "agreement": agreement,
        },
        lambda file: checked(C, file),
    )
    print("Verified threshold and direction fits", counts, agreement, flush=True)


def job():
    from campaign import Work

    return Work(
        "comparison-unit-fit",
        READY,
        ("flock", ".local/coupled-rows.lock", "./run-block-cut", "--unit-fit"),
        (cap.READY, panel.job().marker),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
