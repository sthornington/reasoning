"""Fit arithmetic interventions on a full factorial design while protecting other decisions."""

import math
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_factorial_panel as panel
import dense_three_response_support_replay as h
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "fit"
DONE = ROOT / "weights.json"
f = h.fit
a, n, p, q, D = panel.a, panel.n, panel.p, panel.q, h.D
YES, NO = map(p.ACTIONS.index, ("YES", "NO"))
SEED = 740083
POLICIES = {
    "available": (f.z.BOOST, f.LEARNED),
    "pooled": (f.m.BASE, f.PLAIN),
    "gain": (f.z.BOOST, f.PLAIN),
    "repair": (f.z.surgery.FIT, f.LEARNED),
}
BASE = "available"
MAIN, EQUAL, BINARY, ONE, SHAM = EDITS = (
    "weighted",
    "equal",
    "binary",
    "removal",
    "reassigned",
)
ARMS = (*POLICIES, *EDITS)
SCALE = 8.0


def head(arm):
    if arm not in ARMS:
        raise ValueError("Unknown factorial model")
    if arm in POLICIES:
        return f.head(*POLICIES[arm])
    return ROOT / (arm + ".head")


def config():
    f.checked()
    for s in panel.TRAIN:
        panel.stage().checked(s)
    return {
        "script": checksum(SCRIPT),
        "panel": panel.validate(),
        "prior": read(f.DONE)["digest"],
        "inputs": [read(panel.stage().marker(s))["digest"] for s in panel.TRAIN],
        "seed": SEED,
        "penalty": f.f.ALPHA,
    }


def protected():
    """Index training states by the same requests used to fit the starting rows."""
    import numpy as np

    nonmath = set()
    for s in (a.TRAIN, *a.DEV):
        cases = [item for item in a.panel(s) if item.skill != q.MATH]
        nonmath.update(p.all_requests(cases))
    rows = f.supervision()[0]
    x = f.f.training(D)[0]
    select = np.array([key in nonmath for key, _ in rows])
    if len(x) != len(rows) or not 700 <= select.sum() < len(x):
        raise ValueError("Unexpected protection set")
    return np.column_stack([x[select], np.ones(select.sum())])


def targets(cubes):
    import numpy as np

    direct = np.asarray(
        [[panel.surplus(x) for x in cube] for cube in cubes], dtype=float
    )
    signs = np.asarray(panel.SIGNS)
    means = (direct.mean(1, keepdims=True) + 0.5) / SCALE
    deltas = (direct @ signs) / (16 * SCALE)
    values = (direct + 0.5) / SCALE
    if not np.allclose(values, means + deltas @ signs.T, rtol=0, atol=1.0e-12):
        raise ValueError("Incorrect arithmetic coefficients")
    rng = np.random.default_rng(SEED)
    shuffled = np.stack([rng.permutation(v) for v in deltas])
    return {
        MAIN: values,
        EQUAL: values,
        BINARY: np.sign(values),
        ONE: means + deltas[:, [2]] @ signs[:, [2]].T,
        SHAM: means + shuffled @ signs.T,
    }


def scale_effects(x):
    """Double only the four first-order contrasts. This quadruples their squared loss."""
    import numpy as np

    if len(x) % 16:
        raise ValueError("Broken arithmetic family")
    signs = np.asarray(panel.SIGNS, dtype=float)
    proj = signs @ signs.T / 16
    mat = x.reshape(-1, 16, x.shape[1])
    return (mat + proj @ mat).reshape(x.shape)


def solve(x, guard, errors):
    import numpy as np

    basis, _ = np.linalg.qr(guard.T, mode="reduced")
    available = x - (x @ basis) @ basis.T
    results = {}
    for weighted, keys in [(True, (MAIN, ONE, SHAM)), (False, (EQUAL, BINARY))]:
        design = scale_effects(available) if weighted else available
        residual = np.column_stack([errors[key] for key in keys])
        if weighted:
            residual = scale_effects(residual)
        gram = design @ design.T + f.f.ALPHA * np.eye(len(x))
        fitted = design.T @ np.linalg.solve(gram, residual)
        if not np.isfinite(fitted).all() or np.abs(guard @ fitted).max() > 1.0e-7:
            raise ValueError("Failed nullspace constraint")
        results.update(zip(keys, fitted.T, strict=True))
    return results


def compute():
    import numpy as np

    w = f.load(*POLICIES[BASE])
    keep = protected()
    raw = np.vstack([panel.states(s, D) for s in panel.TRAIN])
    x = np.column_stack([raw, np.ones(len(raw))])
    truth = targets(panel.families()[panel.TRAIN[0]])
    before = x @ (w[YES] - w[NO])
    err = {k: np.tile(v.ravel(), len(panel.TRAIN)) - before for k, v in truth.items()}
    changes = solve(x, keep, err)
    result = {}
    for arm in EDITS:
        delta = changes[arm]
        new = w.copy()
        new[YES] += delta / 2
        new[NO] -= delta / 2
        buf = f.f.c.prior.pack(D - 1, new.astype("<f4"))
        reopened = (
            np.frombuffer(buf, dtype="<f4", offset=4).reshape(w.shape).astype(float)
        )
        shifts = reopened - w
        drift = float(np.max(np.abs(keep @ shifts.T)))
        moved = x @ (reopened[YES] - reopened[NO])
        if (
            drift > 2.0e-6
            or np.any(np.delete(shifts, [YES, NO], axis=0))
            or not np.allclose(moved, before + x @ delta, atol=4.0e-6, rtol=0)
        ):
            raise ValueError("Incorrect physical edit")
        result[arm] = (buf, len(keep), drift, float(np.linalg.norm(delta)))
    return result


@cache
def checked(file=DONE):
    doc = n.STORE.load(file, config())
    seen = {checksum(head(k)) for k in POLICIES}
    reference = head(BASE).read_bytes()
    row_size = (n.D + 1) * 4
    for arm in EDITS:
        path = head(arm)
        blob = path.read_bytes()
        sha, count, drift, movement = doc[arm]
        if (
            sha in seen
            or sha != checksum(path)
            or len(blob) != n.HEAD
            or struct.unpack_from("<i", blob)[0] != D - 1
            or not 700 <= count < 993
            or not 0 <= drift <= 2.0e-6
            or not 0 < movement < math.inf
        ):
            raise ValueError("Invalid factorial weights")
        for i in range(n.K):
            pos = 4 + i * row_size
            changed = blob[pos : pos + row_size] != reference[pos : pos + row_size]
            if changed != (i in (YES, NO)):
                raise ValueError("Unexpected edited row")
        seen.add(sha)
    return doc


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    rows = compute()
    if rows != compute():
        raise ValueError("Nonreproducible edit")
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {}
    for arm, (raw, *stats) in rows.items():
        path = head(arm)
        path.write_bytes(raw)
        doc[arm] = [checksum(path), *stats]
    n.STORE.save(DONE, cfg, doc, checked)
    print(
        "Verified protected arithmetic fits",
        doc[MAIN][1],
        max(vals[2] for vals in doc.values()),
        flush=True,
    )


def job():
    old = f.job()
    return replace(
        old,
        key="portable-exit-factorial-fit",
        command=(*old.command[:-1], SCRIPT.name),
        marker=DONE,
        requires=(f.DONE, *(panel.stage().marker(s) for s in panel.TRAIN)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
