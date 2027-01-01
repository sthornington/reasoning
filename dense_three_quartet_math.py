"""Change the eight comparison rows using balanced training interventions only."""

from collections import defaultdict

import dense_three_margin_math as parent
import dense_three_operand_probe as probe
from dense_action_parent import isolated

MEAN, OFFSET, IGNORE, BOTH, ROTATE = EDITS = (
    parent.MEAN,
    "offset",
    "ignore",
    "both",
    "rotate",
)
basis, solver = parent.basis, parent.solver
STEPS = parent.STEPS


def assignment(keys, rotate=False):
    """Vary only the two facts, or keep each cell but break scenario matching."""
    import numpy as np

    parent.tangent.layout(keys)
    ids = probe.groups(keys)
    if rotate:
        batches = defaultdict(list)
        for j, row in enumerate(ids):
            task, n, _, _, q, rule, code = keys[row[0]]
            batches[task, q, rule, code].append((n, j))
        for batch in batches.values():
            if len(batch) < 4:
                raise ValueError("At least four scenarios needed to break matching")
            ix = [i for _, i in sorted(batch)]
            for col in range(1, 4):
                ids[ix, col] = np.roll(ids[ix, col], col)
    if not np.array_equal(np.sort(ids.ravel()), np.arange(len(keys))):
        raise ValueError("Unbalanced grouping")
    return np.vstack([ids + v * len(keys) for v in range(4)])


def penalties(y, mode, ids):
    """Project onto the constant and the two within-pair nuisance directions."""
    import numpy as np

    if mode not in EDITS[1:]:
        raise ValueError("Invalid comparison penalty")
    g = y[ids]
    part = np.zeros_like(g)
    if mode != IGNORE:
        part += g.mean(axis=1, keepdims=True)
    if mode != OFFSET:
        pair = g.reshape(-1, 2, 2)
        part += (pair - pair.mean(axis=2, keepdims=True)).reshape(g.shape)
    grad = np.empty_like(y)
    grad[ids] = part
    return 0.5 * np.sum(part**2), grad


def loss(y, signed, targets, links):
    fit, derivative = parent.loss(y, signed, targets, None)
    if links is None:
        return fit, derivative
    extra, grad = penalties(y, *links)
    return fit + extra, derivative + grad


engine = isolated(parent)
engine.loss = loss


def learn(x, h, w, guard, keys, votes, original, arms=EDITS):
    """Same strong mean fit in each arm plus one train-only contrast penalty."""
    import numpy as np
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize

    if not arms or not set(arms) <= set(EDITS):
        raise ValueError("Unknown intervention")
    signed = parent.targets(keys, votes, original)[0]
    z, base = parent.initial(x, h, w, guard, keys, votes)
    state = (h + x @ base).reshape(-1, 8)
    y, j = solver.signal_and_jacobian(state)
    norm = np.sqrt(np.mean(y * y))
    scale = norm / np.sqrt(np.mean(np.sum(j * j, axis=1)))
    if not 0 < scale < np.inf:
        raise ValueError("Invalid starting comparison")
    u, lower = parent.design(z, parent.STRONG)
    goals = np.full_like(signed, parent.MARGIN)
    files = {basis.FULL: base.astype("<f4")}
    info = {}
    for a in arms:
        links = None if a == MEAN else (a, assignment(keys, a == ROTATE))
        args = (u, state, norm, scale, signed, goals, links)
        theta = np.zeros(base.size)
        start = engine.objective(theta, *args)[0]
        result = minimize(
            engine.objective,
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
            raise ValueError("Quartet optimization failed", result.message)
        delta = scale * solve_triangular(lower.T, result.x.reshape(-1, 8))
        files[a] = (base + delta).astype("<f4")
        drift = float(np.max(np.abs(guard @ (files[a] - w))))
        if not drift < 1e-4 or not np.allclose(
            z @ delta, x.reshape(-1, x.shape[2]) @ delta, rtol=1e-4, atol=1e-5
        ):
            raise ValueError("Protected commands changed")
        info[a] = [float(start), float(result.fun), int(result.nit), drift]
    return files, info


def measure(scores, keys):
    """Post-fit diagnostics on the real comparison signs, oriented by rule and code."""
    import numpy as np

    if scores.shape != (4, len(keys)) or not np.isfinite(scores).all():
        raise ValueError("Invalid comparisons")
    idx = probe.groups(keys)
    v = (scores * parent.tangent.layout(keys)[1])[:, idx]
    shifted = v - v.mean(2, keepdims=True)
    rise = (v[:, :, 2:] > v[:, :, :2]).all(0)
    ordered = (v[:, :, 2:].min(2) > v[:, :, :2].max(2)).all(0)

    def passed(values):
        return ((values[:, :, :2].max(2) < 0) & (values[:, :, 2:].min(2) > 0)).all(0)

    hit, centered = passed(v), passed(shifted)
    return [
        int(m.sum())
        for m in (rise, ordered, hit, centered, centered & ~hit, hit & ~centered)
    ]


def diagnose(held, keys):

    result = {}
    for a, states in held.items():
        y = solver.signal_and_jacobian(states.reshape(-1, 8))[0].reshape(4, -1)
        result[a] = {"total": measure(y, keys)}
        for task in basis.data.panel.FAMILIES:
            idx = [i for i, k in enumerate(keys) if k[0] == task]
            result[a][task] = measure(y[:, idx], [keys[i] for i in idx])
    return result
