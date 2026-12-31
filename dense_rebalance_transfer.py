"""Test whether independent tasks prefer the same width allocation."""

from statistics import fmean

import dense_rebalance_plan as p
from followups import row


def score(truth, guess):
    pairs = list(zip(truth, guess, strict=True))
    count = sum(u * v > 0 for u, v in pairs)
    regret = fmean(0 if u * v > 0 else abs(u) * (2 if v else 1) for u, v in pairs)
    return count, regret


def pairs(loss):
    return [(a - b) * 0.5 for a, b in zip(loss[1::2], loss[::2], strict=True)]


def omitted(x, y):
    result = []
    for j, pattern in enumerate(x):
        beta = p.ridge(x[:j] + x[j + 1 :], y[:j] + y[j + 1 :])
        result.append(sum(v * q for v, q in zip(pattern, beta, strict=True)))
    return result


def comparisons(budget, obs):
    x = p.draw(budget)
    if len(obs) != 2 * p.N or any(len(r) != 48 for r in obs):
        raise ValueError("Expected fitting observations")
    views = [p.a.metrics(i, False) for i in range(26)]
    profiles = p.profiles()
    local = [
        p.a.summarize(
            p.physical(budget, p.widths(budget, r, sign), profiles)["keep"], views
        )
        for r in x
        for sign in (1, -1)
    ]
    models = {k: pairs([rec[k] for rec in local]) for k in ("peak", "mean")}
    out = []
    for name, indices in (
        ("reasoning", slice(0, 24)),
        ("tools", slice(24, None)),
        ("combined", slice(None)),
    ):
        values = pairs([fmean(v for _, v in r[indices]) for r in obs])
        out.append((name, values))
        models[name] = omitted(x, values)
    return [
        row(budget, name, method, n, f"{error:.5f}")
        for name, truth in out
        for method, estimate in models.items()
        for n, error in [score(truth, estimate)]
    ]
