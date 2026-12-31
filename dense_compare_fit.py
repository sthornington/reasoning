"""Fit bounded final gains from paired contrasts. No decoded labels enter the objective."""

import math
from pathlib import Path

import dense_common_gain as g
import dense_compare_trace as c
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
s, j = c.s, c.j
N = s.N
PENALTY = 0.01
BOUND = 0.5


def config():
    return {
        "driver": checksum(SCRIPT),
        "solver": checksum(Path(g.__file__)),
        "vocab": checksum(Path(g.tab.__file__)),
        "small": read(c.marker(c.BASE))["digest"],
        "donor": read(c.tr.marker(j.WIDE))["digest"],
        "edits": list(c.MODES),
        "penalty": PENALTY,
        "bound": BOUND,
    }


def interaction(keys, y):
    """Project on the two-by-two interaction independently for each name."""
    import numpy as np

    if len(keys) != len(y) or len(set(keys)) != len(keys) or not keys:
        raise ValueError("Unexpected ordering")
    where = {k: i for i, k in enumerate(keys)}
    out = np.zeros(len(keys))
    for i in sorted({k[0] for k in keys}):
        group = [(i, a, b) for a in (0, 1) for b in (False, True)]
        if any(k not in where for k in group):
            raise ValueError("Incomplete two by two")
        ix = [where[k] for k in group]
        x = np.array(y)[ix].reshape(2, 2)
        out[ix] = (x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()).reshape(-1)
    return out


def targets(keys, y, wide):
    import numpy as np

    if (
        len(keys) != N
        or {k[0] for k in keys} != set(range(N // 4))
        or len(y) != N
        or len(wide) != N
    ):
        raise ValueError("Expected fitting histories only")
    orig = np.asarray(y, dtype=float)
    return {
        "center": orig - orig.mean(),
        "self": interaction(keys, orig),
        "direct": np.asarray(wide, dtype=float),
        "transfer": interaction(keys, wide),
    }


def solve(a, b):
    import numpy as np
    from scipy.optimize import minimize

    lam = PENALTY * np.square(a).sum() / len(a)
    if lam <= 0 or not np.isfinite(lam) or not np.isfinite(b).all():
        raise ValueError("Invalid regression")

    def objective(z):
        e = a @ z - b
        return 0.5 * (e @ e + lam * (z @ z)), a.T @ e + lam * z

    result = minimize(
        objective,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-BOUND, BOUND)] * a.shape[1],
        options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 5000, "maxcor": 12},
    )
    x = result.x
    residual = float(np.max(np.abs(x - np.clip(x - result.jac, -BOUND, BOUND))))
    if not result.success or not residual < 1e-4:
        raise ValueError((str(result.message), residual))
    return x, residual


def fit(x, heads, keys, y, wide):
    import numpy as np

    if len(x) != N + s.GUARDS or heads.shape != (4, x.shape[1]):
        raise ValueError("Invalid training dimensions")
    a = (x[:, None, :] * heads[None, :, :]).reshape(-1, x.shape[1])
    fitted = {}
    for m, goal in targets(keys, y, wide).items():
        b = np.zeros((len(x), 4))
        b[:N, 0] = (goal - y) * 0.5
        b[:N, 1] = -b[:N, 0]
        fitted[m] = solve(a, b.reshape(-1))
    return fitted


def checked(file=c.READY, verify=False):
    doc = j.c.load(file, config())
    if set(doc["files"]) != set(c.MODES) or len(set(doc["files"].values())) != len(
        c.MODES
    ):
        raise ValueError("Expected four distinct files")
    for m, sha in doc["files"].items():
        path = c.model(m)
        if path.stat().st_size != c.model(c.BASE).stat().st_size or (
            verify and checksum(path) != sha
        ):
            raise ValueError("Edited file changed")
        data = doc["measure"][m]
        if (
            len(data) != 5
            or not all(math.isfinite(v) and v >= 0 for v in data)
            or data[1] > BOUND + 1e-6
            or data[-1] >= 1e-4
        ):
            raise ValueError("Invalid saved change")
        vals = doc["effect"][m]
        if len(vals) != c.SIZE or any(
            len(v) != 4 or not all(map(math.isfinite, v)) for v in vals
        ):
            raise ValueError("Incomplete predicted changes")
    return doc


def run():
    import numpy as np

    import bit_tensors

    if c.READY.exists():
        return checked(verify=True)
    cfg = config()
    raw = c.checked(c.BASE, verify=True)
    src = c.model(c.BASE)
    if checksum(src) != c.identity(c.BASE)["model"]:
        raise ValueError("Wrong starting file")
    gg = bit_tensors.library()
    gain, pos = g.gain(gg, src)
    table = g.tab.matrix(gg, src, g.WIDTH)
    idx = list(g.tab.ACTIONS.values())
    if tuple(idx) != c.trace.x.TARGETS[4:]:
        raise ValueError("Unexpected vocabulary")
    heads = gg.dequantize(
        table.data.reshape(g.tab.VOCAB, -1)[idx], table.tensor_type
    ).astype(float)
    mm = np.memmap(
        c.marker(c.BASE).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(c.SIZE + len(c.REPEAT), c.trace.stride(c.W) // 4),
    )
    states = mm[: c.SIZE, 52 * g.WIDTH : 53 * g.WIDTH].astype(float)
    keys = [r[0] for r in s.cases()[1][:N]]

    def margin(rows):
        return np.array([v[4] - v[5] for v in rows[:N]])

    y = margin(raw["rows"])
    wide = margin(c.prior(j.WIDE))
    fitted = fit(np.vstack((states[:N], states[2 * N :])), heads, keys, y, wide)
    files, measure, effect = {}, {}, {}
    for m, (x, kkt) in fitted.items():
        new = (gain * (1 + x)).astype("<f4")
        dest = c.model(m)
        files[m] = g.export(src, dest, pos, gain.tobytes(), new.tobytes())
        saved, off = g.gain(gg, dest)
        if pos != off or not np.array_equal(new, saved):
            raise ValueError("Changed saved gains")
        z = saved.astype(float) / gain - 1
        changes = (states * z) @ heads.T
        error = changes[:N, 0] - changes[:N, 1] + y - targets(keys, y, wide)[m]
        measure[m] = [
            float(np.linalg.norm(z)),
            float(np.abs(z).max()),
            float(np.sqrt(np.mean(error**2))),
            float(np.abs(changes[2 * N :]).max()),
            kkt,
        ]
        effect[m] = changes.tolist()
        print("Verified output gain", m, measure[m], flush=True)
    doc = {"files": files, "measure": measure, "effect": effect}
    j.c.save(c.READY, cfg, doc, lambda p: checked(p, True))


def job():
    from campaign import Work

    return Work(
        "compare-gain-fit",
        c.READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--compare-gain"),
        (c.marker(c.BASE), c.tr.marker(j.WIDE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
