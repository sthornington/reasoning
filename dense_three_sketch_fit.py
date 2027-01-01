"""Reduce the comparison to a few directions while accounting for its existing inputs."""

import math
import struct
from pathlib import Path

import dense_three_component_fit as tasks
import dense_three_sketch_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
local = cap.local
ROOT = cap.ROOT / "files"
READY = ROOT / "bank.json"
W = local.W
BASE, RESET = "full", "restore"
MERGE, FIXED, DELTA, WEIGHT, READOUT, THREE, CHANGE, SMALL = EDITS = (
    "merged4",
    "fixed4",
    "change4",
    "weight4",
    "readout3",
    "merged3",
    "change3",
    "weight3",
)
ORDER = (BASE, *EDITS, RESET)
AFTER = (MERGE, THREE, FIXED, READOUT)
SIZE = {a: (8 if a in (BASE, RESET) else int(a[-1])) for a in ORDER}
RIDGE = 0.005


def signal(a):
    import numpy as np

    g, u = a[:, :4], a[:, 4:]
    silu = g * np.exp(-np.logaddexp(0.0, -g))
    return (silu * u) @ np.array([1.0, 1.0, -1.0, -1.0])


def projection(m, k):
    import numpy as np

    if m.ndim != 2 or m.shape[1] != 8 or not 1 <= k <= 8 or not np.isfinite(m).all():
        raise ValueError("Expected eight coordinates")
    _, s, v = np.linalg.svd(m, full_matrices=False)
    if len(s) < k or s[k - 1] <= 0:
        raise ValueError("Missing rank")
    return v[:k].T


def structure():
    # Gates have an almost null [1,1,-1,-1] direction. Values nearly agree.
    import numpy as np

    q = np.zeros((8, 4))
    q[:4, 0] = [0.5, 0.5, 0.5, 0.5]
    q[:4, 1] = [0.5, -0.5, 0.5, -0.5]
    q[:4, 2] = [0.5, -0.5, -0.5, 0.5]
    q[4:, 3] = 0.5
    return q


def loss(params, h, target):
    """Optimize an orthogonal projector using the exact gated comparison."""
    import numpy as np

    b = params.reshape(8, -1)
    dual = b @ np.linalg.inv(b.T @ b)
    p = dual @ b.T
    a = h @ p
    y = signal(a)
    g, u = a[:, :4], a[:, 4:]
    sigmoid = np.exp(-np.logaddexp(0.0, -g))
    signs = np.array([1.0, 1.0, -1.0, -1.0])
    derivative = np.concatenate(
        [u * sigmoid * (1 + g * (1 - sigmoid)) * signs, g * sigmoid * signs], axis=1
    )
    err = y - target
    dy = target @ target
    dh = np.sum(h * h)
    objective = err @ err / dy + RIDGE * np.sum((a - h) ** 2) / dh
    grad = h.T @ (derivative * (2 * err / dy)[:, None] + (2 * RIDGE / dh) * (a - h))
    db = (np.eye(8) - p) @ (grad + grad.T) @ dual
    return objective, db.ravel()


def solve(w, d, h):
    import numpy as np
    from scipy.optimize import minimize

    if d.shape != h.shape or d.shape[1] != 8:
        raise ValueError("Wrong calibration width")
    a = h + d
    target = signal(a)
    if not np.isfinite(target).all() or not np.any(target):
        raise ValueError("Empty comparison")
    result = {BASE: np.eye(8), FIXED: structure()}
    for m, large, small in ((w, WEIGHT, SMALL), (d, DELTA, CHANGE), (a, MERGE, THREE)):
        result[large] = projection(m, 4)
        result[small] = result[large][:, :3]
    initial = result[THREE].ravel()
    fit = minimize(
        loss,
        initial,
        args=(a, target),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-9},
    )
    if not np.isfinite(fit.fun) or fit.fun > loss(initial, a, target)[0] + 1e-10:
        raise ValueError("Failed scalar fit")
    result[READOUT] = np.linalg.qr(fit.x.reshape(8, 3))[0]
    return result


def load_weights():
    import numpy as np

    local.checked()
    parent = local.cut.head(local.cut.FULL).read_bytes()
    raw = local.head(local.FULL).read_bytes()
    if not raw.startswith(parent + struct.pack("<ii", 4, 4)):
        raise ValueError("Changed reference readout")
    w = (
        np.frombuffer(raw, dtype="<f4", offset=len(parent) + 8)
        .reshape(8, W)
        .T.astype(float)
    )
    return parent, w


def factors(w, q):
    import numpy as np

    if q.shape[0] != 8 or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-9):
        raise ValueError("Nonorthogonal basis")
    return np.asarray((w @ q).T, dtype="<f4"), np.asarray(q.T, dtype="<f4")


def reconstruct(a, x, h, rows, mix):

    basis = mix.astype(float)
    compressed = x @ rows.astype(float).T
    if a in AFTER:
        compressed += h @ basis.T
        return compressed @ basis
    return h + compressed @ basis


def calibration():
    import numpy as np

    path = cap.stage().checked()
    rec = cap.earlier
    raw = (
        np.fromfile(path, dtype="<f4", count=rec.N * (W + 12))
        .reshape(rec.N, -1)
        .astype(float)
    )
    x, u, g, v = np.split(raw, [W, W + 4, W + 8], axis=1)
    if not np.isfinite(raw).all() or not np.allclose(
        v, g * np.exp(-np.logaddexp(0.0, -g)) * u, rtol=2e-4, atol=2e-4
    ):
        raise ValueError("Changed gate or value site")
    previous = rec.checked()
    before = np.fromfile(previous, dtype="<f4", count=rec.N * (W + 12)).reshape(
        rec.N, -1
    )
    if not np.array_equal(before[:, :W], x):
        raise ValueError("Block input changed before projection")
    qs = cap.data.questions(cap.data.TRAIN)
    return x, np.column_stack((g, u)), tasks.groups(qs)[2]


def metrics(pred, goal):
    import numpy as np

    a, b = signal(pred), signal(goal)
    return [
        float(np.linalg.norm(pred - goal) / np.linalg.norm(goal)),
        float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        int((a * b > 0).sum()),
    ]


def study(x, h, w, groups):
    import numpy as np

    n = len(x)
    if n != len(h) or len(groups) != n or set(groups.tolist()) != {0, 1, 2, 3}:
        raise ValueError("Expected four complete folds")
    d = x @ w
    goal = h + d
    held = {a: np.full_like(goal, np.nan) for a in ORDER[:-1]}
    for k in range(4):
        test = groups == k
        fitted = solve(w, d[~test], h[~test])
        for a, q in fitted.items():
            held[a][test] = reconstruct(a, x[test], h[test], *factors(w, q))
    measures = {a: metrics(z, goal) for a, z in held.items()}
    return measures, solve(w, d, h)


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown factor")
    return ROOT / ((BASE if a == RESET else a) + ".head")


def deployment(a):
    head(a)
    return local.deployment(local.BASE)


def config():
    return {
        "script": checksum(SCRIPT),
        "capture": checksum(cap.SCRIPT),
        "fold": checksum(tasks.SCRIPT),
        "source": checksum(local.SCRIPT),
        "states": read(cap.READY)["digest"],
        "prior": read(cap.earlier.READY)["digest"],
        "rows": read(local.READY)["digest"],
        "ridge": RIDGE,
        "sizes": SIZE,
    }


def checked(file=READY):
    doc = local.STORE.load(file, config())
    prefix = local.cut.head(local.cut.FULL).read_bytes()
    if (
        any(set(doc[k]) != set(ORDER[:-1]) for k in ("files", "held", "fit"))
        or len(set(doc["files"].values())) != len(ORDER) - 1
    ):
        raise ValueError("Incomplete factor bank")
    for a, sha in doc["files"].items():
        n = SIZE[a]
        raw = head(a).read_bytes()
        magic = -9 if a in AFTER else -8
        if (
            checksum(head(a)) != sha
            or not raw.startswith(prefix + struct.pack("<ii", magic, n))
            or len(raw) != len(prefix) + 8 + 4 * n * (W + 8)
        ):
            raise ValueError("Wrong factor file")
        for k in ("held", "fit"):
            u, s, c = doc[k][a]
            if not (
                0 <= u < math.inf
                and 0 <= s < math.inf
                and type(c) is int
                and 0 <= c <= cap.earlier.N
            ):
                raise ValueError("Invalid comparison error")
    return doc


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    prefix, w = load_weights()
    x, h, groups = calibration()
    held, solution = study(x, h, w, groups)
    doc = {"files": {}, "held": held, "fit": {}}
    goal = x @ w + h
    for a in ORDER[:-1]:
        n = SIZE[a]
        rows, mix = factors(w, solution[a])
        raw = (
            prefix
            + struct.pack("<ii", -9 if a in AFTER else -8, n)
            + rows.tobytes()
            + mix.tobytes()
        )
        head(a).write_bytes(raw)
        saved = np.fromfile(head(a), dtype="<f4", offset=len(prefix) + 8)
        first = saved[: n * W].reshape(n, W)
        last = saved[n * W :].reshape(n, 8)
        if not np.array_equal(first, rows) or not np.array_equal(last, mix):
            raise ValueError("Changed projection on reopen")
        doc["files"][a] = checksum(head(a))
        doc["fit"][a] = metrics(reconstruct(a, x, h, first, last), goal)
        print("Validated projection", a, held[a], doc["fit"][a], flush=True)
    local.STORE.save(READY, config(), doc, checked)


def job():
    from campaign import Work

    return Work(
        "sketch-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--sketch-fit"),
        (local.READY, cap.earlier.READY, cap.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
