"""Compare squared loss against squared hinge loss with one always-on tool adapter."""

import math
from pathlib import Path

import dense_resident_capture as c
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, f, g, m = c.p, c.f, c.g, c.m
DONE = c.ROOT / "fit.json"
PAD, OLD, RESET = c.PAD, "original-fit", "reopen"
ZERO, EFFECT, ANSWER, BOUND, LABEL, MIX = ARMS = (
    "zero",
    "effect",
    "answer",
    "hinge-effect",
    "hinge-answer",
    "hinge-shuffle",
)
ORDER = (PAD, OLD, *ARMS, RESET)


def path(k):
    if k not in ORDER:
        raise ValueError("Unknown resident file")
    if k in (PAD, RESET):
        return c.pad()
    if k == OLD:
        return f.path(f.POST, True)
    return c.ROOT / (k + ".gguf")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "training": read(c.SEEN)["digest"],
        "pad": checksum(c.pad()),
        "teacher": read(f.h.marker(f.h.TRAIN))["digest"],
        "prior_fit": read(f.DONE)["digest"],
        "controls": read(g.marker(PAD))["digest"],
        "solver": checksum(Path(f.__file__)),
        "ridge": p.RIDGE,
    }


def positive(h, b):
    """Active-set solve of min a' H a / 2 - b' a for a >= 0, H positive definite."""
    import numpy as np

    a = np.zeros_like(b, dtype="d")
    free = np.zeros(len(a), dtype=bool)
    for _ in range(10 * len(a) + 1):
        grad = h @ a - b
        if np.all(grad[~free] >= -1e-10):
            if np.min(a) < 0 or np.max(abs(np.minimum(a, grad))) > 1e-8:
                raise ValueError("Invalid hinge multipliers")
            return a
        free[np.argmin(np.where(free, np.inf, grad))] = True
        for _ in range(len(a) + 1):
            trial = np.zeros_like(a)
            trial[free] = np.linalg.solve(h[np.ix_(free, free)], b[free])
            bad = free & (trial <= 0)
            if not bad.any():
                a = trial
                break
            step = np.min(a[bad] / (a[bad] - trial[bad]))
            a += step * (trial - a)
            free &= a > 1e-14
            a[~free] = 0
        else:
            raise ValueError("Hinge inner iteration")
    raise ValueError("Hinge did not reach a stationary point")


def weight(z, base, goal, ridge, hinge):
    import numpy as np

    if (
        not ridge > 0
        or z.ndim != 2
        or base.shape != goal.shape
        or base.shape != (len(z),)
    ):
        raise ValueError("Invalid fit dimensions")
    s = np.sign(goal) if hinge else np.ones(len(goal))
    u = z * s[:, None]
    b = (goal - base) * s
    h = u @ u.T + ridge * np.eye(len(z))
    a = positive(h, b) if hinge else np.linalg.solve(h, b)
    w = u.T @ a
    r = b - u @ w
    delta = np.maximum(r, 0) if hinge else r
    grad = ridge * w - u.T @ delta
    err = float(np.linalg.norm(grad) / max(1.0, np.linalg.norm(u.T @ b)))
    if not err < 1e-7:
        raise ValueError("Weight optimality check failed")
    return w, err


def solve(x, active, base, goals):
    import numpy as np

    if (
        x.ndim != 2
        or active.ndim != 2
        or x.shape[1] != active.shape[1]
        or len(active) >= x.shape[1]
        or not {f.POST, f.ANS, f.MIX} <= goals.keys()
    ):
        raise ValueError("Unmatched protection")
    q = np.linalg.qr(active.T, mode="reduced")[0]
    z = x - (x @ q) @ q.T
    ridge = p.RIDGE * float(np.sum(z * z) / len(z))
    result = {}
    for k, t in zip(
        ARMS,
        (
            np.zeros_like(base),
            goals[f.POST],
            goals[f.ANS],
            goals[f.POST],
            goals[f.ANS],
            goals[f.MIX],
        ),
        strict=True,
    ):
        w, err = weight(z, base, t, ridge, k in (BOUND, LABEL, MIX))
        if np.max(abs(active @ w)) > 1e-6:
            raise ValueError("Guard projection failed")
        rounded = w.astype("<f2")
        if not np.isfinite(rounded).all():
            raise ValueError("Nonfinite export")
        result[k] = (rounded, err)
    return result


def checked(file=DONE):
    doc = m.load(file, config())
    if set(doc["edits"]) != set(ARMS) or len(
        {v["sha256"] for v in doc["edits"].values()}
    ) != len(ARMS):
        raise ValueError("Missing or duplicate corrections")
    for k, d in doc["edits"].items():
        if (
            checksum(path(k)) != d["sha256"]
            or path(k).stat().st_size != d["bytes"]
            or d["bytes"] != c.pad().stat().st_size
            or not 0 <= d["error"] < 1e-7
            or not 0 <= d["training"] <= p.N
            or any(
                not 0 <= d[q] < 1e6 for q in ("norm", "fit", "reasoning", "commands")
            )
        ):
            raise ValueError("Invalid correction")
    if not 0 <= doc["changed"] <= p.N or not 0 <= doc["drift"] < 1e6:
        raise ValueError("Invalid search adapter drift")
    return doc


def run():
    if DONE.exists():
        return checked()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load
    from rule_vote_rank import save_adapter

    cfg = config()
    rec = c.captured()
    fixed = f.captured()
    g.observed(c.PAD)
    previous = f.checked()
    cases = f.t.panels()
    items = cases[f.t.FIT]
    original = f.t.checked(f.t.config(cases), cases, f.t.FIT)
    late = f.h.checked(f.h.config(), f.h.TRAIN)
    keep, _ = f.mask(late["rows"], items)
    if not keep.all() or digest([q.prompt for q in items]) != late["prompts"]:
        raise ValueError("Different training rows")
    goals, lengths = f.targets(original["runs"], late["runs"], late["rows"], keep)
    if any(
        not math.isclose(x, previous["lengths"][k], abs_tol=1e-7)
        for k, x in lengths.items()
    ):
        raise ValueError("Different training signals")
    raw = (
        np.fromfile(c.SEEN.with_suffix(".bin"), dtype="<f4")
        .reshape(p.N, 2 * p.D)
        .astype("d")
    )
    x = raw[:, : p.D] / np.sqrt(
        np.mean(raw[:, p.D :] ** 2, axis=1, keepdims=True) + 1e-5
    )
    base, native = [
        np.asarray([s[0] - s[1] for _, _, s in r["rows"]]) for r in (rec, fixed)
    ]
    active, resid = g.features(c.PAD)
    weights = solve(x, active[:512], base, goals)
    gg = bit_tensors.library()
    old = load(gg, f.prior.path(f.prior.RESET))
    ref = load(gg, c.pad())
    merged = f.prior.merge(old, {})
    if merged.keys() != ref.keys() or any(
        not np.array_equal(merged[q], ref[q]) for q in ref
    ):
        raise ValueError("Padded weight mismatch")
    out = (p.direction(gg)[:, None] / 8).astype("<f2")
    records = {}
    for k, (w, err) in weights.items():
        mats = f.prior.merge(old, {f.prior.A: w[None, :], f.prior.B: out})
        save_adapter(gg, path(k), mats, len(mats))
        a = w.astype("d")
        change = (active @ a) / np.sqrt(np.mean(resid**2, axis=1) + 1e-5)

        def rms(v):
            return float(np.sqrt(np.mean(v**2)))

        records[k] = {
            "sha256": checksum(path(k)),
            "bytes": path(k).stat().st_size,
            "params": sum(z.size for z in mats.values()),
            "error": err,
            "norm": float(np.linalg.norm(a)),
            "training": int(np.sum((base + x @ a >= 0) == (goals[f.ANS] > 0))),
            "fit": rms(change[:512]),
            "reasoning": rms(change[512:704]),
            "commands": rms(change[704:]),
        }
    doc = {
        "edits": records,
        "changed": int(np.sum((base >= 0) != (native >= 0))),
        "drift": rms(base - native),
    }
    m.save(DONE, cfg, doc, checked)
    print("Verified resident corrections", len(records), flush=True)


def job():
    from campaign import Work

    return Work(
        "resident-thought-fit",
        DONE,
        ("./torch-run", "dense_resident_fit.py"),
        (c.SEEN, f.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
