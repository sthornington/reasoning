"""Fit eight existing columns to recover a comparison after physical compression."""

RIDGE = 0.01
STATE, SIGNAL, OUTPUT, CAUSE, CONTROL = METHODS = (
    "state",
    "signal",
    "output",
    "cause",
    "reversed",
)
RAW = "untouched"


def signal_and_jacobian(h):
    import numpy as np

    if h.ndim != 2 or h.shape[1] != 8 or not np.isfinite(h).all():
        raise ValueError("Expected four gates and four values")
    g, u = h[:, :4], h[:, 4:]
    sigmoid = np.exp(-np.logaddexp(0.0, -g))
    sign = np.array([1.0, 1.0, -1.0, -1.0])
    weight = g * sigmoid * sign
    gradient = np.concatenate(
        [sigmoid * (1 + g * (1 - sigmoid)) * u * sign, weight], axis=1
    )
    return (weight * u).sum(1), gradient


def project(x, guard):
    import numpy as np

    if (
        x.ndim != 2
        or guard.ndim != 2
        or x.shape[1] != guard.shape[1]
        or not np.isfinite(guard).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid command constraints")
    _, s, vh = np.linalg.svd(guard, full_matrices=False)
    q = vh[s > 1.0e-10 * s[0]].T
    if not 0 < q.shape[1] < q.shape[0]:
        raise ValueError("No available command complement")
    return x - (x @ q) @ q.T


def solve(kernel, rhs):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    scale = RIDGE * kernel.trace() / len(kernel)
    if not scale > 0 or not np.isfinite(scale):
        raise ValueError("Empty design")
    return cho_solve(cho_factor(kernel + scale * np.eye(len(kernel)), lower=True), rhs)


def refine(x, kernel, current, delta, goal, steps=3):
    """A damped Gauss-Newton update in the eight-row tangent space."""
    import numpy as np

    target = signal_and_jacobian(goal)[0]
    change = delta.copy()
    for _ in range(steps):
        score, j = signal_and_jacobian(current + x @ change)
        alpha = solve(kernel * (j @ j.T), target - score)
        update = x.T @ (alpha[:, None] * j)

        def loss(fraction, change=change, update=update):
            y = current + x @ (change + fraction * update)
            return np.linalg.norm(target - signal_and_jacobian(y)[0])

        rate = min((0.0, 0.125, 0.25, 0.5, 1.0), key=loss)
        if not rate:
            break
        change += rate * update
    return change


def goals(intact, labels):
    """Keep the gate and value differences. Replace only the common value mode."""
    import numpy as np

    if labels.shape != (len(intact), 3) or not np.isfinite(labels).all():
        raise ValueError("Unmatched teacher intervention")
    mean = intact[:, 4:].mean(1)
    scale = np.linalg.norm(labels, axis=0)
    if scale.min() <= 0 or np.linalg.norm(mean) <= 0:
        raise ValueError("No teacher contrast")
    common = labels * (np.linalg.norm(mean) / scale)
    goal = {STATE: intact}
    for a, y in zip((OUTPUT, CAUSE, CONTROL), common.T, strict=True):
        t = intact.copy()
        t[:, 4:] += (y - mean)[:, None]
        goal[a] = t
    return goal


def fit(x, current, intact, labels, guard):
    import numpy as np

    if current.shape != intact.shape or current.shape != (len(x), 8):
        raise ValueError("Incompatible targets")
    z = project(x, guard)
    kernel = z @ z.T
    goal = goals(intact, labels)
    update = z.T @ solve(kernel, np.column_stack([t - current for t in goal.values()]))
    updates = dict(zip(goal, np.split(update, len(goal), axis=1), strict=True))
    updates[SIGNAL] = refine(z, kernel, current, updates[STATE], intact)
    if set(updates) != set(METHODS) or any(
        not np.isfinite(m).all() or np.max(abs(guard @ m)) > 1.0e-6
        for m in updates.values()
    ):
        raise ValueError("Interference with protected commands")
    return updates


def metrics(pred, intact):
    import numpy as np

    y = signal_and_jacobian(intact)[0]
    z = signal_and_jacobian(pred)[0]
    if not np.isfinite(z).all() or np.linalg.norm(y) <= 0:
        raise ValueError("Invalid forecast")
    return [
        float(np.linalg.norm(pred - intact) / np.linalg.norm(intact)),
        float(np.linalg.norm(z - y) / np.linalg.norm(y)),
        int(np.sum(z * y > 0)),
    ]


def study(x, h, w, goal, labels, guard, fold):
    import numpy as np

    current = h + x @ w
    held = {a: np.full_like(goal, np.nan) for a in METHODS}
    if set(fold.tolist()) != set(range(4)):
        raise ValueError("Missing scenario fold")
    for k in range(4):
        test = fold == k
        train = ~test
        update = fit(x[train], current[train], goal[train], labels[train], guard)
        for a, m in update.items():
            packed = (w + m).astype("<f4")
            held[a][test] = h[test] + x[test] @ packed
    update = fit(x, current, goal, labels, guard)
    return {
        RAW: metrics(current, goal),
        **{a: metrics(y, goal) for a, y in held.items()},
    }, update
