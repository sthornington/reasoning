"""Move a single value direction between compressed students without target labels."""

import dense_three_tangent_math as steps

COPY, FIT, VALUE, ANCHOR, WRONG = EDITS = (
    "copy",
    "refit",
    "value",
    "anchored",
    "shuffled",
)
BASE, RESET = steps.BASE, steps.RESET
ORDER = (BASE, *EDITS, RESET)
RIDGE = 0.0001
SEED = 803113


def shuffle(strata):
    """Scramble supervision within a task, instruction direction and alphabet."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    groups = {}
    for i, key in enumerate(strata):
        groups.setdefault(key, []).append(i)
    permutation = np.arange(len(strata))
    for ids in groups.values():
        if len(ids) < 2:
            raise ValueError("Missing negative controls")
        ring = rng.permutation(ids)
        permutation[ring] = np.roll(ring, 1)
    return permutation


def response(h):
    """Exact change in the comparison per unit added to all four values."""
    return steps.solver.signal_and_jacobian(h)[1][:, 4:].sum(1)


def moves(z, gain, anchor, value, signal, strata):
    import numpy as np

    if (
        z.shape != (len(value), len(anchor))
        or any(v.shape != (len(z),) for v in (gain, value, signal))
        or len(strata) != len(z)
    ):
        raise ValueError("Unmatched calibration")
    # The rows of z already exclude the recipient's command space.
    derivative = z * gain[:, None]
    copy = derivative @ anchor
    goals = np.column_stack((signal, signal - copy, signal[shuffle(strata)] - copy))
    adjustment = derivative.T @ steps.solve(derivative @ derivative.T, goals, RIDGE)
    plain = z.T @ steps.solve(z @ z.T, value - z @ anchor, RIDGE)
    matched = anchor + adjustment[:, 1]
    shuffled = anchor + adjustment[:, 2]
    if min(np.linalg.norm(matched), np.linalg.norm(shuffled)) <= 0:
        raise ValueError("Missing calibration effects")
    shuffled = shuffled * (np.linalg.norm(matched) / np.linalg.norm(shuffled))
    return {
        COPY: anchor,
        FIT: adjustment[:, 0],
        VALUE: anchor + plain,
        ANCHOR: matched,
        WRONG: shuffled,
    }


def study(source, target, direction, fold, strata):
    import numpy as np

    dx, dh = source
    x, h, guard = target
    if (
        dx.shape != x.shape
        or dh.shape != h.shape
        or h.shape != (len(x), 8)
        or direction.shape != (x.shape[1],)
        or len(strata) != len(x)
        or set(fold.tolist()) != set(range(4))
    ):
        raise ValueError("Incompatible transfer")
    value = dx @ direction
    signal = value * response(dh)
    z = steps.solver.project(x, guard)
    gain = response(h)
    anchor = steps.solver.project(direction[None], guard)[0]
    held = {a: np.full(len(x), np.nan) for a in EDITS}
    for i in range(4):
        test = fold == i
        train = ~test
        updates = moves(
            z[train],
            gain[train],
            anchor,
            value[train],
            signal[train],
            [strata[j] for j in np.flatnonzero(train)],
        )
        for a, v in updates.items():
            held[a][test] = (x[test] @ v) * gain[test]
    weights = moves(z, gain, anchor, value, signal, strata)

    def score(pred):
        if not np.isfinite(pred).all() or np.linalg.norm(signal) <= 0:
            raise ValueError("No measurable source effect")
        return [
            float(np.linalg.norm(pred - signal) / np.linalg.norm(signal)),
            int(np.count_nonzero(np.sign(pred) == np.sign(signal))),
        ]

    results = {
        a: [*score(held[a]), *score((x @ v) * gain), float(np.linalg.norm(v))]
        for a, v in weights.items()
    }
    return weights, results
