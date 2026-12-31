"""Predict combined interventions from two anchor layers on fitting cases only."""

from itertools import combinations, product
from statistics import fmean

import dense_operand_axis as a
from followups import row

TITLE = "### Can a short intervention sweep predict the best unmeasured pair?"


def reveal(grid, anchor, rect):
    i, j = anchor
    if rect:
        return {k: grid[k] for k in grid if k[0] == i or k[1] == j}
    return {k: grid[k] for k in grid if i in k or j in k}


def predict(observed, anchor, target, rect):
    i, j = anchor
    x, y = target
    if target in observed or anchor not in observed:
        raise ValueError("Expected a held-out pair")
    if rect:
        return observed[x, j] + observed[i, y] - observed[anchor]

    def value(q, r):
        return observed[tuple(sorted((q, r)))]

    return (value(x, i) + value(y, j) + value(x, j) + value(y, i)) / 2 - observed[
        anchor
    ]


def evaluate(grid, rect=False):
    left, right = map(set, zip(*grid, strict=True))
    if rect:
        expected = set(product(left, right))
        cost = len(left) + len(right) - 1
    else:
        expected = set(combinations(sorted(left | right), 2))
        cost = 2 * len(left | right) - 3
    if set(grid) != expected or cost >= len(grid):
        raise ValueError("Invalid search space")
    results = []
    for anchor in sorted(grid):
        observed = reveal(grid, anchor, rect)
        unmeasured = sorted(set(grid) - set(observed))
        if len(observed) != cost:
            raise ValueError("Reference cost changed")
        estimates = {key: predict(observed, anchor, key, rect) for key in unmeasured}
        choice = min(unmeasured, key=lambda k: (-estimates[k], k))
        outcome = grid[choice]
        best = max(grid[k] for k in unmeasured)
        results.append(
            (
                outcome - fmean(grid[k] for k in unmeasured),
                best - outcome,
                int(outcome == best),
                int(outcome > max(observed.values())),
                max(0, outcome - max(observed.values())),
            )
        )
    return cost, results


def describe(title, values, rect):
    lines = []
    for j, criterion in enumerate((title, "Negative worst loss")):
        grid = {key: row0[j] * (1 if j == 0 else -1) for key, row0 in values.items()}
        cost, results = evaluate(grid, rect)
        gain, gap, top, improved, extra = zip(*results, strict=True)
        lines.append(
            row(
                criterion,
                cost,
                len(results),
                len(grid) - cost,
                f"{fmean(gain):+.4f}",
                f"{fmean(gap):.4f}",
                sum(top),
                sum(improved),
                f"{fmean(extra):.4f}",
            )
        )
    return lines


def report():
    if not a.n.FIT.exists():
        return []
    n = a.n
    xs = n.inputs()[: n.N]
    scores = n.checked()[1]
    values = {}
    for key, pair in n.candidates(n.d.base_layers()).items():
        metrics = n.metrics(xs, scores[key])
        values[tuple(pair)] = [fmean(v[j] for v in metrics) for j in range(2)]
    rows = describe("Signed comparison", values, False)
    if a.FIT.exists():
        xs = a.inputs()[: a.N]
        scores = a.checked(a.FIT)[1]
        values = {
            pair: a.stats(xs, scores[key])
            for key, pair in a.exchanges(a.u.plans()[a.u.UNION]).items()
        }
        rows.extend(describe("Robust comparison", values, True))
    return [
        TITLE,
        "",
        "The [short sweep](ACTIVATIONS.md#how-much-of-a-pair-search-could-we-skip) simulates predicting one unmeasured intervention using combinations with two reference layers. Use fitting names only. Higher is better in both columns of scores because the loss is negated. The first search is exploratory. The rule for the 60 exchanges was specified before testing those exchanges.",
        "",
        "Cost counts the initial placements revealed for each choice of references. Trials counts overlapping choices of references. Advantage is the actual score of the predicted winner minus the mean withheld score. Regret is the gap to the best withheld score. Best counts exact wins including ties. Improved counts how often the proposed extra measurement beats the best revealed score. Extra gain averages the improvement when keeping the best of the revealed and proposed placements, including zeros.",
        "",
        "| Criterion | Cost | Trials | Withheld | Advantage | Regret | Best | Improved | Extra gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "This analysis reuses an exhaustive sweep. It estimates potential search cost and does not independently replicate the selection rule. No scores on check names or tool tasks entered the predictions.",
        "",
    ]
