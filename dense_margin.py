"""Fit reversible Q3_K edits against the weaker side of each changed observation."""

import dense_stage as s
import dense_stage_fit as grid
from skills_probe import digest

t, d = s.t, s.d
FIT = s.ROOT / "margins.json"
ARMS = d.MARGIN
RESET = d.MARGIN_RESET
LIMIT = 64
SEED = 435833
GOAL = 1.0
KEEP = 0.75
CENTER = 0.5


def config():
    base = s.checked(s.UNIFORM)
    return {
        "version": 1,
        "stage": base["sha256"],
        "parent": base["config"]["model"],
        "fit_labels": digest([y for p, y in s.panels()[0]]),
        "seed": SEED,
        "limit": LIMIT,
        "goal": GOAL,
        "keep": KEEP,
        "center": CENTER,
        "token": grid.ROW,
    }


def records(file=FIT):
    return grid.validate(file, config(), ARMS, LIMIT)


def design(logits, labels):
    """Oriented difference from the best competitor, for a single mutable token."""
    import numpy as np

    if (
        logits.shape != (s.COUNT, 4)
        or labels.shape != (s.COUNT,)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid training samples")
    yes, no, other, best = logits.T
    if (
        np.any(yes[:64] <= best[:64])
        or not np.isin(labels[:64], [s.data.YES, s.data.NO]).all()
        or np.any(np.isin(other, [s.data.YES, s.data.NO]))
        or np.any(other != other.astype(int))
    ):
        raise ValueError("Unexpected verdict competitor")
    gap = no - np.maximum(yes, best)
    if np.any(gap == 0):
        raise ValueError("Ambiguous action")
    rival = np.where(yes >= best, s.data.YES, other)
    winners = np.where(gap > 0, s.data.NO, rival)
    protect = winners == labels
    # Do not turn any existing request or other premature reply into an early NO.
    protect[64:112] |= gap[64:112] < 0
    lower = np.where(protect & (gap > 0), -(1 - KEEP) * gap, -np.inf)
    upper = np.where(protect & (gap < 0), -(1 - KEEP) * gap, np.inf)
    pairs = np.arange(64).reshape(-1, 2, 2).transpose(0, 2, 1).reshape(-1, 2)
    left, right = pairs.T
    if np.any(labels[left] == labels[right]):
        raise ValueError("Missing reversal")
    op = labels[left] == s.data.NO
    return gap, lower, upper, np.where(op, left, right), np.where(op, right, left)


def solve(x, old, step, labels):
    import numpy as np

    if (
        x.shape != (s.COUNT, s.DIM + 4)
        or step.shape != (s.DIM,)
        or old.shape != step.shape
        or not np.isfinite(x).all()
        or not np.isfinite(step).all()
        or not np.isin(old, np.arange(-4, 4)).all()
    ):
        raise ValueError("Wrong activation or code shape")
    gap, lower, upper, neg, pos = design(x[:, -4:], labels)
    active = (old > -4) & (old < 3) & (step != 0)
    moves = (x[:, : s.DIM] * step).T.copy()
    moves = np.concatenate((moves, -moves))
    a, b = moves[:, neg], moves[:, pos]
    midpoint = (a + b) / 2

    def loss(n, p):
        # For each matched pair both verdicts must beat their rival.
        worst = np.minimum(gap[neg] + n, -gap[pos] - p)
        return np.square(np.maximum(GOAL - worst, 0)).mean(axis=-1)

    def fit(guard, center):
        room = active.reshape(-1, 16).sum(axis=1) // 2
        delta = np.zeros(s.DIM, dtype=np.int16)
        shift = np.zeros(s.COUNT)
        current = loss(shift[neg], shift[pos])
        for _ in range(LIMIT):
            valid = np.tile(active & (delta == 0) & (room.repeat(16) > 0), 2)
            if guard:
                valid &= (moves <= upper - shift).all(axis=1)
                valid &= (moves >= lower - shift).all(axis=1)
            if center:
                mid = (shift[neg] + shift[pos]) / 2
                valid &= (np.abs(midpoint + mid) <= CENTER).all(axis=1)
            costs = loss(shift[neg] + a, shift[pos] + b)
            costs[~valid] = np.inf
            j = int(np.argmin(costs))
            if current - costs[j] <= 1e-10:
                break
            i = j % s.DIM
            delta[i] = 1 if j < s.DIM else -1
            room[i // 16] -= 1
            shift += moves[j]
            current = costs[j]
        if not delta.any():
            raise ValueError("No feasible improvement")
        expected = (x[:, : s.DIM] * step) @ delta
        if not np.allclose(shift, expected, rtol=1e-10, atol=1e-10):
            raise ValueError("Inconsistent projection")
        if guard and (
            np.any(expected < lower - 1e-10) or np.any(expected > upper + 1e-10)
        ):
            raise ValueError("Endangered a protected decision")
        if center and np.max(abs(expected[neg] + expected[pos])) > 2 * CENTER + 1e-10:
            raise ValueError("Moved the decision threshold")
        return delta

    directed = fit(True, True)
    protected = fit(True, False)
    free = fit(False, False)
    matched = grid.matched(directed, active, step, SEED)
    return dict(zip(ARMS, [directed, protected, free, matched, -directed], strict=True))


def plans(x, old, step, cfg):
    import numpy as np

    labels = [y for p, y in s.panels()[0]]
    if cfg != config() or cfg["fit_labels"] != digest(labels):
        raise ValueError("Different fitting labels")
    return solve(x, old, step, np.array(labels))


def run():
    grid.export(FIT, config, plans, records)


def jobs():
    from campaign import Work

    yield Work(
        "margin-fit",
        FIT,
        ("./torch-run", "dense_margin.py"),
        (s.marker(s.RESET), t.marker(s.RESET, "tools")),
    )
    yield from s.follow(d.MARGIN_ORDER, FIT, "margin")


def later():
    yield from s.later(d.MARGIN_ORDER, FIT, "margin")


if __name__ == "__main__":
    run()
