"""Fit nonlinear comparison margins with a smooth penalty on weak linked decisions."""

from collections import defaultdict

import dense_three_mix_fit as basis

MEAN, WORST, KEEP, PLACEBO, DAMP = EDITS = (
    "mean",
    "weakest",
    "preserve",
    "reassign",
    "damped",
)
RIDGE = 0.001
STRONG = 1.0
PENALTY = 0.02
STEPS = 28
MARGIN = 0.5
solver = basis.solver
tangent = basis.old.factors.source


def groups(keys):
    """Two sets of eight per example, changing which record is relevant."""
    import numpy as np

    cells = defaultdict(list)
    for i, (kind, n, x, y, _, _, code) in enumerate(keys):
        for axis, fixed in enumerate((y, x)):
            cells[kind, n, axis, fixed, code].append(i)
    if not cells or any(len(v) != 8 for v in cells.values()):
        raise ValueError("Incomplete groups of eight")
    base = np.array(list(cells.values()))
    return np.hstack([base + j * len(keys) for j in range(4)])


def targets(keys, votes, original):
    import numpy as np

    n = len(keys)
    if (
        votes.shape != (n,)
        or original.shape != (n,)
        or not np.isfinite(votes).all()
        or np.any(np.abs(votes) > 1)
        or not np.isin(original, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid votes")
    signed = votes * tangent.layout(keys)[1]
    agree = votes * original * np.asarray([2 * k[5] - 1 for k in keys]) > 0
    rotate = basis.old.factors.transfer.shuffle([(k[0], k[5], k[6]) for k in keys])
    return np.tile(signed, 4), np.tile(agree, 4), np.tile(agree[rotate], 4)


def loss(y, votes, goals, linked):
    """Squared hinge, or RMS of those losses within each matched group."""
    import numpy as np

    deficit = np.maximum(0, goals - np.sign(votes) * y)
    value = 0.5 * np.abs(votes) * deficit**2
    derivative = -votes * deficit
    if linked is None:
        return value.sum(), derivative
    sample = value[linked]
    scale = np.sqrt(np.mean(sample**2, axis=1) + 1e-8)
    # Every decision appears twice. Normalize so equal losses match the mean fit.
    weighted = sample / scale[:, None]
    coeff = np.bincount(linked.ravel(), weights=weighted.ravel(), minlength=len(y)) / 2
    return scale.sum() * linked.shape[1] / 2, derivative * coeff


def design(z, ridge=RIDGE):
    import numpy as np
    from scipy.linalg import cholesky, solve_triangular

    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += ridge * np.trace(gram) / len(z)
    lower = cholesky(gram, lower=True)
    u = solve_triangular(lower, z.T, lower=True).T.copy()
    return u, lower


def objective(coef, u, h, norm, scale, signed, goals, linked):
    import numpy as np

    w = coef.reshape(-1, 8)
    y, j = solver.signal_and_jacobian(h + scale * (u @ w))
    fit, dy = loss(y / norm, signed, goals, linked)
    grad = u.T @ (dy[:, None] * j) * (scale / norm) + PENALTY * w
    return fit + PENALTY * 0.5 * np.sum(coef**2), grad.ravel()


def initial(x, h, w, guard, keys, votes):
    """Rebuild the four-description baseline inside each training fold."""
    import numpy as np

    n = len(keys)
    if (
        x.ndim != 3
        or x.shape[:2] != (4, n)
        or h.shape != (4, n, 8)
        or w.shape != (x.shape[2], 8)
    ):
        raise ValueError("Unmatched views")
    before = h + x @ w
    z = solver.project(x.reshape(4 * n, -1), guard)
    y = solver.signal_and_jacobian(before[0])[0]
    target = votes * tangent.layout(keys)[1] * np.sqrt(np.mean(y * y))
    common = basis.old.factors.common(z[:n], z[:n] @ z[:n].T, before[0], target)
    first = (w + common).astype("<f4").astype(float)
    mid = h + x @ first
    delta = basis.ridge(z, (mid[0] - mid).reshape(-1, 8))
    four = (first + delta).astype("<f4").astype(float)
    return z, four


def learn(x, h, w, guard, keys, votes, original, arms=EDITS):
    import numpy as np
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize

    if not arms or not set(arms) <= set(EDITS):
        raise ValueError("Unknown constraint")
    signed, agree, other = targets(keys, votes, original)
    linked = groups(keys)
    z, base = initial(x, h, w, guard, keys, votes)
    state = (h + x @ base).reshape(-1, 8)
    y, j = solver.signal_and_jacobian(state)
    norm = np.sqrt(np.mean(y * y))
    scale = norm / np.sqrt(np.mean(np.sum(j * j, axis=1)))
    if not 0 < scale < np.inf:
        raise ValueError("Empty comparison")
    files = {basis.FULL: base.astype("<f4")}
    info = {}
    current = None
    for a in arms:
        penalty = STRONG if a == DAMP else RIDGE
        if current != penalty:
            u, lower = design(z, penalty)
            current = penalty
        protect = (
            agree
            if a in (KEEP, DAMP)
            else other
            if a == PLACEBO
            else np.zeros_like(agree)
        )
        args = (
            u,
            state,
            norm,
            scale,
            signed,
            MARGIN * (1 + protect),
            None if a == MEAN else linked,
        )
        theta = np.zeros(base.size)
        start = objective(theta, *args)[0]
        result = minimize(
            objective,
            theta,
            args=args,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": STEPS, "ftol": 1e-10, "gtol": 1e-8},
        )
        if (
            not (result.success or (result.status == 1 and result.nit == STEPS))
            or not 0 < result.fun < start
        ):
            raise ValueError("Margin optimization failed", result.message)
        delta = scale * solve_triangular(lower.T, result.x.reshape(-1, 8))
        files[a] = (base + delta).astype("<f4")
        drift = float(np.max(np.abs(guard @ (files[a] - w))))
        if not drift < 1e-4 or not np.allclose(
            z @ delta, x.reshape(-1, x.shape[2]) @ delta, rtol=1e-4, atol=1e-5
        ):
            raise ValueError("Guard projection failed")
        info[a] = [float(start), float(result.fun), int(result.nit), drift]
    return files, info
