"""Turn matched teacher decisions into two pairs of signed SiLU products."""

import dense_three_relearn_math as solver

SINGLE, PAIRED, OTHER, SHORT, SELF = EDITS = (
    "single",
    "paired",
    "opposite",
    "direct",
    "self",
)
BASE = "start"
RESET = "restore"
ORDER = (BASE, *EDITS, RESET)


def layout(keys):
    """Only grouping, requested position, instruction direction and code are inputs."""
    import numpy as np

    index = {k: i for i, k in enumerate(keys)}
    if len(index) != len(keys) or not keys:
        raise ValueError("Expected unique design cells")
    query = []
    polarity = []
    exchange = []
    changed = []
    for kind, n, a, b, who, rule, c in keys:
        if any(i not in (0, 1) for i in (a, b, who, rule)) or c not in (
            "word",
            "ab",
            "ba",
        ):
            raise ValueError("Unknown grouping")
        query.append(1 - 2 * who)
        polarity.append((2 * rule - 1) * (-1 if c == "ba" else 1))
        # Use the teacher on the other query while keeping the same evidence.
        exchange.append(index[kind, n, a, b, 1 - who, rule, c])
        # Control changes just the other fact and asks about it.
        changed.append(index[kind, n, a ^ who, b ^ (1 - who), 1 - who, rule, c])
    return tuple(map(np.asarray, (query, polarity, exchange, changed)))


def average(keys, verdicts):
    """Orient teacher replies toward a single premise, removing rule and alphabet."""
    import numpy as np

    if len(keys) != len(verdicts) or not np.isin(verdicts, (-1, 0, 1)).all():
        raise ValueError("Bad response votes")
    cells = {}
    for k, r in zip(keys, verdicts, strict=True):
        cells.setdefault(k[:5], []).append((2 * k[5] - 1) * r)
    if any(len(v) != 6 for v in cells.values()):
        raise ValueError("Incomplete teacher cell")
    means = {k: sum(v) / 6 for k, v in cells.items()}
    return np.array([means[k[:5]] for k in keys])


def encode(who, sign, want, other, gate, value):
    # SiLU(g) - SiLU(-g) = g. Use two mirrored pairs.
    import numpy as np

    g = sign * gate
    s = g * who
    common = (want + other) * (value * 0.5)
    contrast = who * (want - other) * (value * 0.5)
    return np.column_stack([g, s, -s, -g, common, contrast, contrast, common])


def targets(keys, estimates, start):
    import numpy as np

    if start.shape != (len(keys), 8) or not np.isfinite(start).all():
        raise ValueError("Unexpected comparison coordinates")
    who, sign, query, changed = layout(keys)
    long, direct, own = estimates
    if any(v.shape != (len(keys),) or not np.isfinite(v).all() for v in estimates):
        raise ValueError("Wrong vote vector")
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    y = rms(solver.signal_and_jacobian(start)[0])
    if min(y, rms(start[:, :4]), rms(start[:, 4:])) <= 0:
        raise ValueError("Missing signal energy")
    gate = np.sqrt(y * rms(start[:, :4]) / rms(start[:, 4:]))
    value = y / gate
    out = {}
    for name, v, u in (
        (SINGLE, long, long),
        (PAIRED, long, long[query]),
        (OTHER, long, long[changed]),
        (SHORT, direct, direct[query]),
        (SELF, own, own[query]),
    ):
        h = encode(who, sign, v, u, gate, value)
        if not np.allclose(
            solver.signal_and_jacobian(h)[0], sign * v * y, rtol=1.0e-10, atol=1.0e-10
        ):
            raise ValueError("Counterfactual target changed the requested margin")
        out[name] = h
    if not np.allclose(np.linalg.norm(out[OTHER]), np.linalg.norm(out[PAIRED])):
        raise ValueError("Unmatched intervention energy")
    return out


def predict(x, guard, initial, w, keys, estimates):
    import numpy as np

    if len(x) != len(keys) or w.shape != (x.shape[1], 8):
        raise ValueError("Misaligned comparison data")
    z = solver.project(x, guard)
    goals = targets(keys, estimates, initial)
    rhs = np.column_stack([goals[a] - initial for a in EDITS])
    update = z.T @ solver.solve(z @ z.T, rhs)
    files = {
        a: (w + d).astype("<f4")
        for a, d in zip(EDITS, np.split(update, len(EDITS), axis=1), strict=True)
    }
    if any(
        not np.isfinite(v).all() or np.max(np.abs(guard @ (v - w))) >= 1.0e-4
        for v in files.values()
    ):
        raise ValueError("Changed protected commands")
    return files


def study(x, guard, h, w, keys, estimates):
    import numpy as np

    fold = np.array([k[1] % 4 for k in keys])
    if set(fold.tolist()) != set(range(4)):
        raise ValueError("Expected four scenario folds")
    start = h + x @ w
    held = {a: np.full_like(start, np.nan) for a in EDITS}
    for i in range(4):
        test = fold == i
        train = ~test
        part = [keys[j] for j in np.flatnonzero(train)]
        weights = predict(
            x[train],
            guard,
            start[train],
            w,
            part,
            [v[train] for v in estimates],
        )
        for a, coef in weights.items():
            held[a][test] = h[test] + x[test] @ coef
    return {BASE: start, **held}, predict(x, guard, start, w, keys, estimates)


def interrogate(keys, coords):
    """Replace only the second gate pair with its counterpart from the other query."""
    import numpy as np

    _, _, other, _ = layout(keys)
    changed = coords.copy()
    changed[:, 1:3] = coords[other, 1:3]
    own = solver.signal_and_jacobian(coords)[0]
    swapped = solver.signal_and_jacobian(changed)[0]
    if not np.isfinite(swapped).all():
        raise ValueError("Bad intervention")
    return own, swapped
