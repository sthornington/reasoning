"""Estimate downstream effects of equal-cost changes to layer widths."""

import math
import random
from statistics import fmean

import dense_budget_plan as a
import dense_turn_cases as turns

SEED, N, STEP, RIDGE = 580140, 32, 4, 8
BUDGETS = (23, 16)
WIDE, EVEN, PEAK = "wide", "even", "peak"
GUIDED, REVERSE, BEST, RANDOM = "guided", "reverse", "best", "random"
EXPORT = (GUIDED, REVERSE, BEST)
ARMS = (*EXPORT, RANDOM, EVEN, PEAK)


def prompts(test):
    # Four task families x two opposing prompts x three stages. The other
    # split uses two different pairs per family, one on each difficulty.
    ids = a.g.tr.a.c.d.inputs()
    tools = [seq for seq, _ in turns.checked()]

    def panel(start, stride, pairs, calls):
        work = [
            ids[start + stage * stride + 2 * i + d]
            for stage in range(3)
            for i in pairs
            for d in (0, 1)
        ]
        return work + calls

    train = panel(0, 128, (0, 17, 34, 51), tools[:24])
    check = panel(512, 64, range(1, 32, 4), tools[24:72])
    if (
        len(train) != 48
        or len(check) != 96
        or len(set(map(tuple, train + check))) != 144
    ):
        raise ValueError("Repeated training or validation history")
    return check if test else train


def draw(budget):
    if budget not in BUDGETS:
        raise ValueError("Unknown width")
    rng = random.Random(SEED + budget)
    result = []
    for _ in range(N):
        x = [-1] * a.LAYERS
        for part in a.PARTS:
            for i in rng.sample(part, len(part) // 2):
                x[i] = 1
        result.append(x)
    if len({tuple(s * v for v in x) for x in result for s in (-1, 1)}) != 2 * N:
        raise ValueError("Redundant design")
    return result


def widths(budget, x, sign=1):
    if (
        len(x) != a.LAYERS
        or set(x) != {1, -1}
        or sign not in (-1, 1)
        or any(sum(x[i] for i in part) for part in a.PARTS)
    ):
        raise ValueError("Unbalanced trade")
    return [budget + sign * STEP * v for v in x]


def physical(budget, width, profiles):
    keep = [p[n][2] for p, n in zip(profiles, width, strict=True)]
    return {"keep": keep, "shape": a.shape(keep, budget)}


def profiles():
    a.g.checked()
    return [a.sweep(a.metrics(i, False)) for i in range(a.LAYERS)]


def ridge(x, y):
    # Solve (X'X + ridge I) b = X'y. All 26 columns are measured
    # jointly and each layer class is balanced on every row.
    n = a.LAYERS
    if len(x) != len(y) or not x or any(len(r) != n for r in x):
        raise ValueError("Unpaired scores")
    vectors = list(zip(*x, strict=True))
    mat = [
        [sum(i * j for i, j in zip(v, w, strict=True)) for w in (*vectors, y)]
        for v in vectors
    ]
    for j in range(n):
        mat[j][j] += RIDGE
    for j in range(n):
        p = mat[j][j]
        if not p > 0:
            raise ValueError("Unstable ridge")
        unit = [z / p for z in mat[j]]
        for k in range(n):
            if k != j:
                mat[k] = [z - mat[k][j] * q for z, q in zip(mat[k], unit, strict=True)]
        mat[j] = unit
    out = [row[-1] for row in mat]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("Invalid estimate")
    return out


def choose(x, y):
    b = ridge(x, y)
    signs = [-1] * a.LAYERS
    for part in a.PARTS:
        for i in sorted(part, key=lambda k: (-b[k], k))[: len(part) // 2]:
            signs[i] = 1
    return signs, b


def estimates(budget, loss):
    x = draw(budget)
    if len(loss) != 2 * N or not all(math.isfinite(z) and z >= 0 for z in loss):
        raise ValueError("Incomplete comparisons")
    y = [(minus - plus) / 2 for plus, minus in zip(loss[::2], loss[1::2], strict=True)]
    signs, b = choose(x, y)
    selected = []
    forecast = []
    for j in range(N):
        other, w = choose(x[:j] + x[j + 1 :], y[:j] + y[j + 1 :])
        selected.append(other)
        forecast.append(sum(i * k for i, k in zip(x[j], w, strict=True)))
    winner = min(range(2 * N), key=loss.__getitem__)
    stable = [sum(z[i] == s for z in selected) for i, s in enumerate(signs)]
    planned = {
        GUIDED: widths(budget, signs),
        REVERSE: widths(budget, signs, -1),
        BEST: widths(budget, x[winner // 2], (-1) ** (winner % 2)),
        RANDOM: widths(budget, x[0]),
        EVEN: [budget] * a.LAYERS,
        PEAK: [len(k) for k in a.checked()[f"peak-{budget}"]["keep"]],
    }
    return {
        "widths": planned,
        "benefit": b,
        "stable": stable,
        "winner": winner,
        "correct": sum(v * z > 0 for v, z in zip(y, forecast, strict=True)),
        "error": fmean(abs(v - z) for v, z in zip(y, forecast, strict=True)),
        "null_error": fmean(map(abs, y)),
    }
