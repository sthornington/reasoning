"""Remove the span of retained inputs before fitting a two-token correction."""

from pathlib import Path

import dense_reasoning_protect_trace as t

r, c, m = t.base, t.c, t.base.m
SCRIPT = Path(__file__)
MARGIN = 3.0
RIDGE = 0.015
FIXED, SOFT, LOOSE, SWAP = ARMS = ("protected", "softened", "unrestricted", "reversed")
RELAX = 0.003
ROUNDS = 5


def subtract(x, guard):
    """Orthogonally project off the measured inputs, accounting for duplicates."""
    import numpy as np

    if (
        x.ndim != 2
        or guard.ndim != 2
        or guard.shape[1] != x.shape[1]
        or not len(guard)
        or not all(np.isfinite(z).all() for z in (x, guard))
    ):
        raise ValueError("Need matched finite vectors")
    a = guard.astype(np.float64)
    norms = np.linalg.norm(a, axis=1)
    if not (norms > 0).all():
        raise ValueError("Zero protected vector")
    a /= norms[:, None]
    eigen, basis = np.linalg.eigh(a @ a.T)
    live = eigen > eigen.max() * 1.0e-11
    project = basis[:, live]
    tmp = (x @ a.T) @ project
    residual = x - (((tmp / eigen[live]) @ project.T) @ a)
    if np.linalg.norm(residual @ a.T) > 1.0e-5 * np.linalg.norm(x):
        raise ValueError("Residual changed a protected direction")
    relaxed = x - (((tmp / (eigen[live] + RELAX)) @ project.T) @ a)
    return residual, relaxed, int(live.sum())


def solve(x, shifts, inputs=None):
    """Ridge in example space. Left and right sides of each pair stay together."""
    import numpy as np

    if (
        x.ndim != 2
        or len(x) != len(shifts)
        or len(x) % 2
        or not np.isfinite(shifts).all()
    ):
        raise ValueError("Invalid matched regression")
    k = (x if inputs is None else inputs) @ x.T
    ridge = RIDGE * np.median(np.diag(k))
    if not ridge > 0:
        raise ValueError("No unprotected signal")
    k[np.diag_indices_from(k)] += ridge
    return x.T @ np.linalg.solve(k, shifts)


def desired(z, other, labels):
    """Only reward missing margin. Never push down an existing answer."""
    import numpy as np

    if (
        z.shape != (len(labels), 2)
        or other.shape != labels.shape
        or not np.isin(labels, [0, 1]).all()
        or not np.all(labels[::2] != labels[1::2])
    ):
        raise ValueError("Expected a binary action change")
    pos = np.arange(len(labels))
    rival = np.maximum(z[pos, 1 - labels], other)
    increase = np.maximum(0, MARGIN + rival - z[pos, labels])
    return np.eye(2)[labels] * increase[:, None]


def proposals(train, guard, scores, other, y):
    import numpy as np

    direct = desired(scores, other, y)
    reverse = desired(scores, other, 1 - y)
    x, relaxed, rank = subtract(train, guard)
    fixed, control = np.split(solve(x, np.column_stack([direct, reverse])), 2, axis=1)
    loose = solve(train, direct)
    soft = solve(relaxed, direct, train)
    if min(np.linalg.norm(v) for v in (fixed, control, loose)) <= 0:
        raise ValueError("Empty rule transfer")
    control *= np.linalg.norm(fixed) / np.linalg.norm(control)
    if np.max(np.abs(guard @ fixed)) > 1e-5:
        raise ValueError("Anchor changed before rounding")
    return {FIXED: fixed, SOFT: soft, LOOSE: loose, SWAP: control}, rank


def inputs():
    import numpy as np

    t.checked()
    history, scale, basis, *_ = m.d.readout()
    labels = t.requests()
    code = np.asarray(c.config()["vocab"])
    tokens = np.array([v for _, v in labels[:2]])
    index = np.array([list(code).index(k) for k in tokens])
    x = np.fromfile(t.DATA, dtype="<f4").reshape(t.N, c.width())
    features, h, logits, top = np.split(
        x, [r.r.WIDTH, r.r.WIDTH + r.p.W, r.r.WIDTH + r.p.W + len(code)], axis=1
    )
    top = top.reshape(t.N, c.TOP, 2)
    rms = np.sqrt(np.mean(h.astype(np.float64) ** 2, axis=1) + r.EPS)
    if (
        not np.isfinite(x).all()
        or np.any(logits.max(1) > top[:, 0, 1])
        or np.linalg.norm(h @ basis.T / rms[:, None] - logits)
        > 0.01 * np.linalg.norm(logits)
    ):
        raise ValueError("Bad residual or logits")
    scores = logits[: t.EXIT, index].astype(np.float64)
    rival = top[: t.EXIT, :, 1]
    other = np.where(np.isin(top[: t.EXIT, :, 0], tokens), -np.inf, rival).max(1)
    y = np.array([int(v == tokens[1]) for _, v in labels[: t.EXIT]])
    if (
        not np.isfinite(other).all()
        or any(v != tokens[y[j]] for j, (_, v) in enumerate(labels[: t.EXIT]))
        or not (y[::2] != y[1::2]).all()
    ):
        raise ValueError("Wrong binary token inventory")
    # Both B-first layouts in each wording are repair targets. A-first layouts
    # and the entire earlier decision fit (including its stops) are anchors.
    repair = np.tile(np.repeat([False, True, True, False], 48), 2)
    normalized = features / rms[:, None]
    seen = set()
    protected = []
    for (key, _), v in zip(labels[t.EXIT :], normalized[t.EXIT :], strict=True):
        if tuple(key) not in seen:
            protected.append(v)
            seen.add(tuple(key))
    for key, v in zip(c.t.ids_checked(), history / scale[:, None], strict=True):
        if tuple(key) not in seen:
            protected.append(v)
            seen.add(tuple(key))
    for j in np.flatnonzero(~repair):
        key = tuple(labels[j][0])
        if key not in seen:
            protected.append(normalized[j])
            seen.add(key)
    if any(tuple(labels[j][0]) in seen for j in np.flatnonzero(repair)):
        raise ValueError("Attempt to change a protected prompt")
    dual = np.linalg.solve(basis @ basis.T, basis)[index]
    if not np.allclose(dual @ basis.T, np.eye(len(code))[index], atol=1.0e-7):
        raise ValueError("Readout not invertible")
    return (
        normalized[: t.EXIT],
        np.asarray(protected),
        scores,
        other,
        y,
        repair,
        dual,
        basis,
        index,
    )


def encode(ideal, step, old, basis, dual, index):
    """Use feedback from the decoded logit changes to adjust nearest codes."""
    import numpy as np

    target = ideal.astype(np.float32, copy=False)
    dual = dual.astype(np.float32, copy=False)
    head = basis[index].astype(np.float32, copy=False)
    if (
        target.shape != (old.shape[1], 2)
        or old.shape != step.shape
        or not np.isfinite(target).all()
    ):
        raise ValueError("Unexpected token objective")
    best = np.zeros_like(old)
    minimum = np.full(len(target), np.inf)
    drive = target.copy()
    for _ in range(ROUNDS):
        actual = r.p.q6.snap(dual.T @ drive.T, step, old)
        residual = target - ((actual - old) * step).T @ head.T
        loss = np.sum(residual**2, axis=1)
        use = loss < minimum
        best[:, use] = actual[:, use]
        minimum = np.minimum(minimum, loss)
        drive += 0.65 * residual
    return best


def polish(codes, step, old, head, target):
    """Take one bounded integer sweep in the two measured token directions."""
    import numpy as np

    values = codes.copy()
    err = target.T - head @ ((values - old) * step)
    start = (err * err).sum(0)
    for j in np.argsort(-np.linalg.norm(head, axis=0), kind="stable"):
        a, b = head[:, j]
        v = step[j]
        dot = v * (a * err[0] + b * err[1])
        cost = (a * a + b * b) * v * v
        move = ((2 * dot > cost) & (values[j] < 31)).astype(np.int8)
        move -= ((2 * dot < -cost) & (values[j] > -32)).astype(np.int8)
        values[j] += move
        dx = move * v
        err[0] -= a * dx
        err[1] -= b * dx
    after = target.T - head @ ((values - old) * step)
    if np.any((after * after).sum(0) > start + 1e-11):
        raise ValueError("Integer score refinement worsened a column")
    return values


def stats(z, other, labels):
    import numpy as np

    idx = np.arange(len(z))
    a = z[idx, labels] > np.maximum(z[idx, 1 - labels], other)
    valid = z.max(1) > other
    paired = a.reshape(2, 4, 24, 2).all(axis=(0, 3))
    return [int(valid.sum()), int(a.sum()), *(int(v) for v in paired.sum(1))]
