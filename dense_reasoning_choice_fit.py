"""Separate the legal response vocabulary from a change of decision."""

from pathlib import Path

import dense_reasoning_choice_data as d

SCRIPT = Path(__file__)
SEED = 27010261
RIDGE = 0.16
MARGIN = 2.5
COST = 0.12
BOUND = 3.0
dset, c, r, p = d.t, d.c, d.r, d.p


def orientation(pairs, y, size):
    """Contrast two teacher replies. Reversing both rows leaves the fit invariant."""
    import numpy as np

    i, j = pairs.T
    if len(set(pairs.ravel())) != pairs.size or (y[i] == y[j]).any():
        raise ValueError("Decisions must differ on disjoint pairs")
    return np.eye(size)[y[i]] - np.eye(size)[y[j]]


def stability(x, pairs, y, size, groups):
    """Mean cross-example agreement within skill, without self-products."""
    import numpy as np

    a, b = pairs.T
    dif = x[a] - x[b]
    teacher = orientation(pairs, y, size)
    if len(groups) != len(dif) or not np.isfinite(dif).all():
        raise ValueError("Incompatible groups")
    score = np.zeros(x.shape[1])
    for key in sorted(set(groups)):
        ids = np.flatnonzero(np.asarray(groups) == key)
        if len(ids) < 2:
            raise ValueError("A skill needs multiple examples")
        z = dif[ids]
        cross = ((teacher[ids].T @ z) ** 2).sum(0) - 2 * (z**2).sum(0)
        score += cross / (len(ids) * (len(ids) - 1))
    power = np.mean(x * x, axis=0)
    return score / (power + RIDGE * power.mean() + 1e-15)


def orders(x, pairs, y, size, groups):
    import numpy as np

    reference = p.fit.orders("cpu")
    scores = stability(x, pairs, y, size, groups)
    return {
        "consistent": np.argsort(-scores, kind="stable")[: r.ACTIVE],
        "sensitive": reference[p.fit.FIT].numpy(),
        "random": reference[p.fit.RANDOM].numpy(),
    }


def common(logits, legal, rivals, scores, ids):
    """Raise every legal token equally against the strongest illegal competitor."""
    import numpy as np

    known = (ids[None, None, :] == rivals[:, :, None]) & legal[:, None, :]
    outside = np.where(known.any(2), -np.inf, scores).max(1)
    inside = np.where(legal, logits, -np.inf).max(1)
    if not np.isfinite(outside - inside).all():
        raise ValueError("Need a valid and an invalid token")
    return np.maximum(0, MARGIN + outside - inside)[:, None] * legal


def reversed_half(groups):
    import numpy as np

    rng = np.random.default_rng(SEED)
    signed = np.ones(len(groups))
    for k in sorted(set(groups)):
        rows = np.flatnonzero(np.asarray(groups) == k)
        if len(rows) % 2:
            raise ValueError("Unbalanced control")
        signed[rng.permutation(rows)[: len(rows) // 2]] = -1
    return signed


def ridge(x, target, other=None):
    import numpy as np

    gram = x.T @ x
    if other is not None:
        gram += COST * (other.T @ other)
    power = np.diag(gram).copy()
    if not power.mean() > 0:
        raise ValueError("No feature energy")
    gram[np.diag_indices_from(gram)] += RIDGE * (power + power.mean())
    return np.linalg.solve(gram, x.T @ target)


def contrast(x, y, legal, pairs, logits, groups):
    import numpy as np

    # Fit the missing teacher margin to the half-difference. Penalize ordinary
    # outputs, so a large common shift cannot cheaply mimic a reversal.
    i, j = pairs.T
    direction = orientation(pairs, y, logits.shape[1])
    legal_rival = legal.copy()
    legal_rival[np.arange(len(y)), y] = False
    best = np.where(legal_rival, logits, -np.inf).max(1)
    gap = logits[np.arange(len(y)), y] - best
    need = np.clip((MARGIN - np.minimum(gap[i], gap[j])) * 0.5, 0, BOUND)
    aim = direction * need[:, None]
    cancel = reversed_half(groups)
    solution = ridge((x[i] - x[j]) * 0.5, np.hstack([aim, aim * cancel[:, None]]), x)
    return np.split(solution, 2, axis=1)


def project(basis, coefficients):
    """Smallest residual displacement yielding the requested normalized logits."""
    import numpy as np

    return basis.T @ np.linalg.solve(basis @ basis.T, coefficients.T)


def limit(delta, bound=BOUND):
    import numpy as np

    norm = np.linalg.norm(delta)
    if not 0 < norm < np.inf or not bound > 0:
        raise ValueError("Degenerate transfer")
    return delta * (min(norm, bound) / norm)


def proposals(x, y, legal, pairs, groups, basis, logits, format_target):
    import numpy as np

    base = limit(project(basis, ridge(x, format_target)))
    aligned, sham = contrast(x, y, legal, pairs, logits, groups)
    move = limit(project(basis, aligned))
    other = project(basis, sham)
    if not np.linalg.norm(other) > 0:
        raise ValueError("Empty control")
    other *= np.linalg.norm(move) / np.linalg.norm(other)
    return {"response": base, "decision": base + move, "scrambled": base + other}
