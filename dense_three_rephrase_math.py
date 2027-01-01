"""Learn a single file from paired histories, keeping deployment independent."""

import dense_three_port_math as transfer
import dense_three_tangent_math as source

BASE, RESET, ORIGINAL = source.BASE, source.RESET, source.COMMON
GATE, VALUE, JOINT, SIGNAL, HYBRID, SHUFFLE = EDITS = (
    "match-gates",
    "match-values",
    "joint",
    "two-signals",
    "hybrid",
    "shuffled",
)
ORDER = (BASE, ORIGINAL, *EDITS, RESET)
RIDGE = source.solver.RIDGE


def common(z, kernel, states, desired):
    """An exact linear fit in the common direction of the four values."""
    import numpy as np

    before, grad = source.solver.signal_and_jacobian(states)
    j = source.restrict(grad, source.COMMON)
    alpha = source.solve(kernel * (j @ j.T), (desired - before)[:, None], RIDGE)
    result = source.RATE * (z.T @ (alpha * j))
    if np.any(result[:, :4]) or not np.all(result[:, 4:] == result[:, 4, None]):
        raise ValueError("Unexpected common direction")
    return result


def learn(x, h, w, guard, keys, votes):
    """Use equal weight for the two texts. No answers to the second text are needed."""
    import numpy as np

    n = len(keys)
    if (
        not n
        or x.ndim != 3
        or x.shape[:2] != (2, n)
        or h.shape != (2, n, 8)
        or w.shape != (x.shape[2], 8)
    ):
        raise ValueError("Inconsistent paired inputs")
    if votes.shape != (n,) or not np.isfinite(votes).all() or np.max(np.abs(votes)) > 1:
        raise ValueError("Invalid teacher votes")
    design = x.reshape(2 * n, -1)
    z = source.solver.project(design, guard)
    kernel = z @ z.T
    base = h.reshape(2 * n, 8) + design @ w
    scale = np.sqrt(np.mean(source.solver.signal_and_jacobian(base[:n])[0] ** 2))
    target = votes * source.layout(keys)[1] * scale
    # Reconstruct the original single-description fit on the training fold only.
    old = common(z[:n], kernel[:n, :n], base[:n], target)
    first, second = np.split(base + design @ old, 2)
    strata = [(k[0], k[5], k[6]) for k in keys]
    wrong = transfer.shuffle(strata)
    # The first text should stay fixed. Map the second to its counterpart.
    residual = np.column_stack([first - second, first[wrong] - second])
    rhs = np.vstack([np.zeros_like(residual), residual])
    # Reduce peak memory by releasing the normal-equation solution between variants.
    align, shuffled = np.split(z.T @ source.solve(kernel, rhs, RIDGE), 2, axis=1)
    if min(np.linalg.norm(align), np.linalg.norm(shuffled)) <= 0:
        raise ValueError("Missing paired contrast")
    shuffled *= np.linalg.norm(align) / np.linalg.norm(shuffled)
    gates = align.copy()
    gates[:, 4:] = 0
    values = align.copy()
    values[:, :4] = 0
    repeated = np.tile(target, 2)
    signal = common(z, kernel, base, repeated)
    hybrid = gates + common(z, kernel, base + design @ gates, repeated)
    updates = {
        ORIGINAL: old,
        GATE: old + gates,
        VALUE: old + values,
        JOINT: old + align,
        SIGNAL: signal,
        HYBRID: hybrid,
        SHUFFLE: old + shuffled,
    }
    out = {a: (w + v).astype("<f4") for a, v in updates.items()}
    if any(
        not np.isfinite(matrix).all() or np.max(np.abs(guard @ (matrix - w))) >= 1e-4
        for matrix in out.values()
    ):
        raise ValueError("Protected command drift")
    if not np.array_equal(out[JOINT][:, :4], out[GATE][:, :4]) or not np.array_equal(
        out[JOINT][:, 4:], out[VALUE][:, 4:]
    ):
        raise ValueError("Unmatched intervention rows")
    return out


def study(x, h, w, guard, keys, votes):
    import numpy as np

    fold = np.array([k[1] % 4 for k in keys])
    if set(fold) != {0, 1, 2, 3}:
        raise ValueError("Expected four entire-scenario folds")
    held = {a: np.full_like(h, np.nan) for a in (ORIGINAL, *EDITS)}
    for k in range(4):
        test = fold == k
        train = ~test
        part = [keys[i] for i in np.flatnonzero(train)]
        files = learn(x[:, train], h[:, train], w, guard, part, votes[train])
        for a, coef in files.items():
            held[a][:, test] = h[:, test] + x[:, test] @ coef
    if any(not np.isfinite(v).all() for v in held.values()):
        raise ValueError("Unscored case")
    return {BASE: h + x @ w, **held}, learn(x, h, w, guard, keys, votes)
