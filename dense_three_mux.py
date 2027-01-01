"""Learn a two-input selector in four existing SwiGLU channels."""

from collections import defaultdict

RIDGE, GAIN = 0.01, 1.5
DIRECT, POOL, ROUTE, SWAP, WIDE, OTHER = EDITS = (
    "direct",
    "pool",
    "route",
    "swap",
    "wide",
    "other",
)
AMPLITUDE = {POOL: 0, ROUTE: 1, SWAP: -1, WIDE: 4, OTHER: -4}
SIGNS = (1, 1, -1, -1)
POSITIONS = (1, -1, 1, -1)


def anchors(qs, premise):
    """Measure low and high responses on agreements, averaging over both names."""
    import numpy as np

    if len(qs) != len(premise) or not np.isfinite(premise).all():
        raise ValueError("Mismatched premise signals")
    groups = defaultdict(list)
    worlds = set()
    for q, response in zip(qs, premise, strict=True):
        if q.kind != "parcel" or q.limit not in (0, 1, 2):
            raise ValueError("Unexpected training problem")
        worlds.add(q.world)
        if q.left == q.right:
            groups[q.world, q.limit, q.left].append(response)
    if (
        not worlds
        or len(groups) != 6 * len(worlds)
        or any(len(g) != 12 for g in groups.values())
    ):
        raise ValueError("Incomplete matching numbers")
    levels = {k: float(np.mean(v)) for k, v in groups.items()}
    center = {
        i: np.mean([levels[i, j, h] for j in range(3) for h in range(2)])
        for i in worlds
    }
    return np.array(
        [
            [levels[q.world, q.limit, h] - center[q.world] for h in (q.left, q.right)]
            for q in qs
        ]
    )


def labels(qs):
    import numpy as np

    return np.array(
        [
            [2 * q.query - 1, (2 * q.direction - 1) * (-1 if q.code == "ba" else 1)]
            for q in qs
        ],
        dtype=float,
    )


def targets(values, conditions):
    """Positive delivery favors YES or A. Each sign gets one gate per position."""
    import numpy as np

    if (
        values.shape != conditions.shape
        or values.ndim != 2
        or values.shape[1] != 2
        or not np.isfinite(values).all()
        or not np.all(np.abs(conditions) == 1)
    ):
        raise ValueError("Bad record or instruction codes")
    who, code = conditions.T
    gates = GAIN * (code[:, None] * SIGNS + who[:, None] * POSITIONS - 1)
    avg = values.mean(axis=1, keepdims=True)
    split = (values[:, 1:] - values[:, :1]) / 2
    rows = {DIRECT: np.repeat(avg + who[:, None] * split, 4, axis=1)}
    rows.update({k: avg + v * split * POSITIONS for k, v in AMPLITUDE.items()})
    return gates, rows


def residual(x, guard):
    """Project an update off all training command states."""
    import numpy as np

    if (
        x.ndim != 2
        or guard.ndim != 2
        or guard.shape[1] != x.shape[1]
        or not 0 < len(guard) < x.shape[1]
        or not all(np.isfinite(v).all() for v in (guard, x))
    ):
        raise ValueError("Bad protected inputs")
    _, s, vh = np.linalg.svd(guard, full_matrices=False)
    q = vh[s > s[0] * 1e-10].T
    if q.shape[1] == 0:
        raise ValueError("Empty protection")
    return x - (x @ q) @ q.T, q.shape[1]


def solve(features, correction):
    import numpy as np

    gram = features @ features.T
    strength = RIDGE * gram.trace() / len(gram)
    if not strength > 0 or not np.isfinite(correction).all():
        raise ValueError("Degenerate fit")
    gram.flat[:: len(gram) + 1] += strength
    return features.T @ np.linalg.solve(gram, correction)


def signal(gate, up):
    import numpy as np

    return ((gate * np.exp(-np.logaddexp(0, -gate))) * up) @ np.asarray(SIGNS)


def train(qs, x, gate, up, guard):
    """Each prediction in the probe table excludes two entire scenarios."""
    import numpy as np

    if (
        x.shape[0] != len(qs)
        or gate.shape != up.shape
        or up.shape != (len(qs), 4)
        or len({q.uid for q in qs}) != len(qs)
    ):
        raise ValueError("Misaligned state rows")
    worlds = np.array([q.world for q in qs])
    if set(worlds) != set(range(8)):
        raise ValueError("Unexpected calibration folds")
    clean, rank = residual(x, guard)
    cond = labels(qs)
    values = anchors(qs, up.mean(1))
    goals, projected = targets(values, cond)
    # Additional probe columns are for reporting only. Their coefficients never ship.
    design = np.column_stack(
        [
            goals - gate,
            *(projected[a] - up for a in EDITS),
            cond,
            values[:, 1] - values[:, 0],
            projected[DIRECT][:, 0],
        ]
    )
    pred = np.zeros_like(design)
    for i in range(4):
        test = worlds % 4 == i
        delta = solve(clean[~test], design[~test])
        pred[test] = x[test] @ delta
    agree = [int(n) for n in np.sum(pred[:, -4:-2] * cond > 0, axis=0)]
    disagree = np.array([q.limit == 1 and q.left != q.right for q in qs])
    if disagree.sum() != 192:
        raise ValueError("Wrong disagreement panel")
    agreement = pred[:, -2:] * design[:, -2:] > 0
    agree.extend(int(v) for v in agreement[disagree].sum(0))
    estimates = {}
    for j, arm in enumerate(EDITS, 1):
        s = signal(gate + pred[:, :4], up + pred[:, 4 * j : 4 * j + 4])
        right = s * cond[:, 1] * projected[DIRECT][:, 0] > 0
        estimates[arm] = [int(right.sum()), int(right[disagree].sum())]
    delta = solve(clean, design[:, :-4])
    if np.max(np.abs(guard @ delta)) > 1e-6:
        raise ValueError("Projection leaked")
    changes = {
        arm: (delta[:, :4].T, delta[:, 4 * j : 4 * j + 4].T)
        for j, arm in enumerate(EDITS, 1)
    }
    return changes, {"rank": rank, "probe": agree, "cv": estimates}
