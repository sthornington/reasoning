"""Aggregate candidate rankings and preservation of individual abilities."""

import itertools

import rule_margin_trade as trade
from followups import row


def concordance(predicted, observed):
    if len(predicted) != len(observed):
        raise ValueError("Missing candidate")
    good = bad = tied = 0
    for i, j in itertools.combinations(range(len(observed)), 2):
        if observed[i] == observed[j]:
            continue
        if predicted[i] == predicted[j]:
            tied += 1
        elif (predicted[i] > predicted[j]) == (observed[i] > observed[j]):
            good += 1
        else:
            bad += 1
    return good, bad, tied


def report():
    if not trade.DONE.is_file():
        return []
    data = trade.records()
    original, parent, _ = trade.sources()
    options = trade.pool(original)
    selected = data["choices"]
    scores = data["scores"]
    actual = scores["joint"]
    rankings = []
    for k in trade.METHODS:
        idx = selected[k]
        rank = 1 + sum(score > actual[idx] for score in actual)
        counts = (
            concordance(scores[k], actual) if k in ("restore", "drop") else ["–"] * 3
        )
        rankings.append(row(k, ", ".join(map(str, options[idx])), rank, *counts))
    totals = []
    kept = []
    for split in trade.m.STAGES:
        baseline = parent[split]["base"]
        prior = trade.hits(baseline)
        cases = [
            (trade.s.PARENT, baseline),
            (trade.PARENT, parent["files"][trade.PARENT]["tests"][split]),
        ]
        if split == "selection":
            cases.append(("additional cuts only", data["paid"]))
        cases.extend((name, v["tests"][split]) for name, v in data["files"].items())
        for name, rows in cases:
            lowest, mean, n = trade.score(prior, rows)
            now = trade.hits(rows)
            totals.append(
                row(split, name, f"{100 * lowest:.1f}%", f"{100 * mean:.1f}%", n)
            )
            for skill in trade.FAMILIES:
                a, b = prior[skill], now[skill]
                kept.append(
                    row(
                        split,
                        name,
                        skill,
                        len(a),
                        len(b),
                        len(a & b),
                        len(a - b),
                        len(b - a),
                    )
                )
    payment = ", ".join(sorted(data["payment"], key=int))
    model = data["files"][trade.ARMS[0]]
    return [
        "### Can four restorations protect the weakest skill at the same size?",
        "",
        f"The [layer allocation test](ACTIVATIONS.md#which-four-restorations-should-we-pay-for) ranks 60 equal-cost alternatives to Path. Each restores three groups in each listed layer and removes three more in each of layers {payment}. Four rules chose {len(set(selected.values()))} distinct layouts. A repeated layout is a tie. Each export has {model['parameters']:,} parameters and {model['bytes']:,} bytes with its adapter. Reload and rollback passed.",
        "",
        "Rank uses the measured Selection scores of all 60 layouts, with tied layouts sharing rank. The last three columns count predicted orderings among all pairs of layouts with different measured scores. These comparisons share data and layouts. Joint observes the combined effects directly. Random draws one layout.",
        "",
        "| Method | Restored layers | Rank | Correct order | Reversed | Predicted tie |",
        "|---|---|---:|---:|---:|---:|",
        *rankings,
        "",
        "Minimum and mean refer to the percentage of Half High successes retained in each of seven skills. Score breaks ties by the total number of successes across those skills. Supplied histories and preceding tokens make this a diagnostic. The autonomous evaluations use independently reloaded files.",
        "",
        "| Split | Layout | Minimum | Mean | Total |",
        "|---|---|---:|---:|---:|",
        *totals,
        "",
        "Each search here requires all actions through a correct verdict for one evidence condition. Supplied readings count separately. Each other skill requires both answers in a pair.",
        "",
        "| Split | Layout | Skill | Prior | Now | Kept | Missed | Added |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *kept,
        "",
    ]
