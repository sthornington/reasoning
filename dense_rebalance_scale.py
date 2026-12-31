"""Predict the smaller budget's preferences using only the first sweep."""

from statistics import fmean

import dense_rebalance as study
import dense_rebalance_transfer as compare
from followups import row

plan = study.plan
SOURCE, TARGET = 23, 16


def differences(observations):
    values = observations[1 : 1 + 2 * plan.N]
    if len(values) != 2 * plan.N or any(len(v) != 48 for v in values):
        raise ValueError("Incomplete paired measurements")
    return {
        key: compare.pairs([fmean(v for _, v in r[subset]) for r in values])
        for key, subset in (
            ("reasoning", slice(0, 24)),
            ("tools", slice(24, None)),
            ("combined", slice(None)),
        )
    }


def forecast(observations):
    train, target = plan.draw(SOURCE), plan.draw(TARGET)
    seen = {tuple(s * v for v in x) for x in train for s in (1, -1)}
    if any(tuple(x) in seen for x in target):
        raise ValueError("A target pattern or its opposite was used for fitting")
    output = {}
    for key, y in differences(observations).items():
        beta = plan.ridge(train, y)
        output[key] = [sum(i * j for i, j in zip(x, beta, strict=True)) for x in target]
    return output


def report():
    if not all(study.marker(b, study.FIT).is_file() for b in (SOURCE, TARGET)):
        return []
    pred = forecast(study.checked(SOURCE, study.FIT)["observations"])
    other = study.checked(TARGET, study.FIT)["observations"]
    rows = []
    for key, truth in differences(other).items():
        for rule, guess in pred.items():
            count, excess = compare.score(truth, guess)
            rows.append(
                row(key, rule, count, f"{excess:.6f}", f"{fmean(map(abs, truth)):.6f}")
            )
    return [
        "**Can one sweep predict a deeper cut?** [Freeze the 23-group rule](ACTIVATIONS.md#can-we-predict-which-layers-to-spare-before-measuring-the-smaller-budget) and predict the preferred assignment in 32 disjoint 16-group pairs. Excess is the mean cost in nats of a wrong choice relative to always picking the better allocation. Random is its expectation under a fair coin. The prompts and base network are shared.",
        "",
        "| Measured at 16 | Fitted at 23 | Correct /32 | Excess | Random |",
        "|---|---|---:|---:|---:|",
        *rows,
        "",
    ]
