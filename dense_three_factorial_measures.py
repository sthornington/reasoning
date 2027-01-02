"""Paired edge diagnostics for four independent high/low premise changes."""

import math
import random
from statistics import fmean

import dense_three_factorial_replay as r

f, c = r.fit, r.panel
act = r.h.g.act
ALL, SWITCH, STABLE, OTHER, REMOVAL = ("all", "switch", "stable", "other", "removed")


def contrasts(values):
    """All four signed components and the nonadditive remainder for one cube."""
    if len(values) != 16 or any(len(v) != r.n.K for v in values):
        raise ValueError("Expected sixteen score vectors")
    means = tuple(map(fmean, zip(*values, strict=True)))
    main = [
        tuple(
            math.fsum(s[k] * y for s, y in zip(c.SIGNS, col, strict=True)) / 16
            for col in zip(*values, strict=True)
        )
        for k in range(4)
    ]
    estimated = [
        tuple(
            mu + sum(s[k] * main[k][j] for k in range(4)) for j, mu in enumerate(means)
        )
        for s in c.SIGNS
    ]
    residual = [
        tuple(x - y for x, y in zip(row, pred, strict=True))
        for row, pred in zip(values, estimated, strict=True)
    ]
    if any(
        abs(fmean(col)) > 1.0e-9
        or any(
            abs(fmean(s[k] * y for s, y in zip(c.SIGNS, col, strict=True))) > 1.0e-9
            for k in range(4)
        )
        for col in zip(*residual, strict=True)
    ):
        raise ValueError("Invalid main effects")
    return means, main, residual


def margin(score):
    return score[f.YES] - score[f.NO]


def response(values):
    mu, main, residual = contrasts(values)
    roles = []
    for k in range(4):
        signed = margin(main[k]) * c.EFFECTS[k]
        upward = switched = matched = 0
        for role, i, j in c.edges():
            if k != role:
                continue
            left, right = values[i], values[j]
            upward += int(c.EFFECTS[k] * (margin(right) - margin(left)) > 0)
            targets = act(tuple(right))[0], act(tuple(left))[0]
            if targets[0] != targets[1]:
                switched += 1
                forward = tuple(y + 2 * dy for y, dy in zip(left, main[k], strict=True))
                back = tuple(y - 2 * dy for y, dy in zip(right, main[k], strict=True))
                matched += int((act(forward)[0], act(back)[0]) == targets)
        roles.append((signed, upward, switched, matched))
    return (abs(margin(mu)), math.sqrt(fmean(margin(x) ** 2 for x in residual))), roles


def edges(count):
    if not 0 < count <= c.N:
        raise ValueError("Unknown family count")
    out = {k: set() for k in (ALL, SWITCH, STABLE, OTHER, REMOVAL)}
    for family, cube in enumerate(c.families()[c.TEST[0]][:count]):
        for role, i, j in c.edges():
            key = family, role, i, j
            out[ALL].add(key)
            change = (c.surplus(cube[i]) >= 0) != (c.surplus(cube[j]) >= 0)
            out[SWITCH if change else STABLE].add(key)
            if change:
                out[REMOVAL if role == 2 else OTHER].add(key)
    if [len(v) for v in out.values()] != [count * u for u in (32, 12, 20, 9, 3)]:
        raise ValueError("Missing crossings")
    return out


def outcomes(series, forms, count):
    if not forms:
        raise ValueError("No arithmetic forms")
    keys = {(r.q.MATH, i, j) for i in range(count) for j in range(16)}
    if any(not keys <= series[s][0].keys() for s in forms):
        raise ValueError("Incomplete arithmetic outcomes")
    right = {(i, j) for k, i, j in keys if all(series[s][0][k, i, j][1] for s in forms)}
    pairs = {
        (i, k, j, l)
        for i, k, j, l in edges(count)[ALL]
        if (i, j) in right and (i, l) in right
    }
    complete = {i for i in range(count) if all((i, j) in right for j in range(16))}
    return right, pairs, complete


def difference(before, after, count):
    """Keep the 32 overlapping pairs of a family together in every resample."""
    delta = [0] * count
    for family, *_ in after - before:
        delta[family] += 1
    for family, *_ in before - after:
        delta[family] -= 1
    rng = random.Random(705453)
    dist = sorted(sum(rng.choices(delta, k=count)) for _ in range(1000))
    return (
        len(before & after),
        len(after - before),
        len(before - after),
        sum(delta),
        dist[24],
        dist[974],
    )
