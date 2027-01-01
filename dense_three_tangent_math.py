"""Direct teacher supervision of the signed comparison in its tangent space."""

from itertools import product

import dense_three_twin_math as parent
from dense_action_parent import isolated

BASE, RESET = parent.BASE, parent.RESET
average, layout, interrogate = parent.average, parent.layout, parent.interrogate
solver = isolated(parent.solver)
solver.RIDGE = 0.0001
RATE = 0.5
COMMON, FREE, GATE, VALUE, BRIEF, SELF, REVERSE = EDITS = (
    "shared",
    "all",
    "gates",
    "values",
    "brief",
    "student",
    "reverse",
)
ORDER = (BASE, *EDITS, RESET)
MODES = (FREE, GATE, VALUE, COMMON)
RIDGES = (0.01, 0.0001, 0.000001)
TEACHING = ("long", "direct", "margin")
RATES = (0.5, 1.0)
GRID = tuple(product(MODES, RIDGES, TEACHING, RATES))


def restrict(j, mode):

    if mode not in MODES or j.ndim != 2 or j.shape[1] != 8:
        raise ValueError("Expected four gate and four value derivatives")
    p = j.copy()
    if mode == COMMON:
        p[:, 4:] = j[:, 4:].mean(1, keepdims=True)
    if mode == GATE:
        p[:, 4:] = 0
    elif mode != FREE:
        p[:, :4] = 0
    return p


def problem(keys, estimates, start):
    import numpy as np

    if (
        start.shape != (len(keys), 8)
        or len(estimates) != 3
        or any(
            v.shape != (len(keys),) or not np.isfinite(v).all() or np.abs(v).max() > 1
            for v in estimates
        )
    ):
        raise ValueError("Unmatched vote data")
    sign = layout(keys)[1]
    old, grad = solver.signal_and_jacobian(start)
    y = np.sqrt(np.mean(old * old))
    if not y > 0:
        raise ValueError("Empty starting comparison")
    long, short, own = (v * sign for v in estimates)
    # Compare fitting desired responses to pushing only weak or incorrect margins.
    rhs = np.column_stack(
        (
            long * y - old,
            short * y - old,
            np.maximum(0, 0.25 * y - np.sign(long) * old) * np.sign(long),
            own * y - old,
        )
    )
    return grad, rhs


def solve(kernel, rhs, ridge):
    """Require a symmetric, finite Gram matrix and check relative residual."""
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    scale = ridge * kernel.trace() / len(kernel)
    if (
        not scale > 0
        or not np.isfinite(kernel).all()
        or not np.allclose(kernel, kernel.T, rtol=1.0e-10, atol=1.0e-10)
    ):
        raise ValueError("Invalid derivative kernel")
    a = (kernel + kernel.T) * 0.5 + scale * np.eye(len(kernel))
    solution = cho_solve(cho_factor(a, lower=True), rhs)
    relative = np.linalg.norm(a @ solution - rhs, axis=0) / np.maximum(
        np.linalg.norm(rhs, axis=0), 1e-10
    )
    if not np.isfinite(relative).all() or np.max(relative) > 1.0e-6:
        raise ValueError("Unstable derivative fit")
    return solution


def deltas(x, guard, start, keys, estimates):
    import numpy as np

    z = solver.project(x, guard)
    kernel = z @ z.T
    grad, rhs = problem(keys, estimates, start)
    updates = {}
    for mode in MODES:
        j = restrict(grad, mode)
        cols = (0, 1, 3) if mode == COMMON else (0,)
        alpha = solve(kernel * (j @ j.T), rhs[:, cols], solver.RIDGE)
        for a, v in zip(
            (COMMON, BRIEF, SELF) if mode == COMMON else (mode,), alpha.T, strict=True
        ):
            updates[a] = RATE * (z.T @ (v[:, None] * j))
    updates[REVERSE] = -updates[COMMON]
    if set(updates) != set(EDITS) or not np.all(
        updates[COMMON][:, 4:] == updates[COMMON][:, 4, None]
    ):
        raise ValueError("Wrong constrained update")
    return updates


def predict(x, guard, initial, w, keys, estimates):
    import numpy as np

    out = {}
    for a, d in deltas(x, guard, initial, keys, estimates).items():
        coef = (w + d).astype("<f4")
        if not np.isfinite(coef).all() or np.max(np.abs(guard @ (coef - w))) >= 1e-4:
            raise ValueError("Changed protected command")
        out[a] = coef
    return out


def study(x, guard, h, w, keys, estimates):
    z = isolated(parent)
    z.predict = predict
    z.EDITS = EDITS
    return z.study(x, guard, h, w, keys, estimates)


def sweep(x, guard, start, keys, estimates):
    """Read-only exploratory grid. Predict held comparisons in double precision."""
    import numpy as np

    folds = np.array([k[1] % 4 for k in keys])
    if set(folds) != {0, 1, 2, 3}:
        raise ValueError("Missing scenario fold")
    z = solver.project(x, guard)
    k = z @ z.T
    result = {cell: np.full_like(start, np.nan, dtype=float) for cell in GRID}
    for i in range(4):
        test = folds == i
        train = ~test
        part = [keys[q] for q in np.flatnonzero(train)]
        grad, rhs = problem(part, [v[train] for v in estimates], start[train])
        cross = k[np.ix_(test, train)]
        kernel = k[np.ix_(train, train)]
        for mode in MODES:
            j = restrict(grad, mode)
            jac = kernel * (j @ j.T)
            for ridge in RIDGES:
                alpha = solve(jac, rhs[:, :3], ridge)
                for target, v in zip(TEACHING, alpha.T, strict=True):
                    step = cross @ (v[:, None] * j)
                    for rate in RATES:
                        result[mode, ridge, target, rate][test] = (
                            start[test] + rate * step
                        )
    return result
