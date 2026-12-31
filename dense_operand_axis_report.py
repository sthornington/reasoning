"""Report signed effects when crossing the value or the threshold separately."""

from itertools import combinations
from statistics import fmean

import dense_operand_axis as a
from followups import row

TITLE = "### Which digit acts as the other operand?"


def measurements(xs, rows):
    summary = {label: a.metrics(xs, records) for label, records in rows.items()}
    effects = []
    gaps = []
    for label, metrics in summary.items():
        for key in a.SETTINGS:
            values = metrics[key]
            effects.append(
                row(
                    label,
                    key,
                    *(f"{fmean(x[j] for x in values):+.4f}" for j in range(4)),
                    *(sum(x[j] for x in values) for j in range(4, 8)),
                )
            )
        gap = [
            v[0] - t[0] for v, t in zip(metrics[a.VALUE], metrics[a.BOUND], strict=True)
        ]
        gaps.append(row(label, *a.n.d.r.interval(gap)))
    return [
        "Check names only. Positive response means the verdict shifts against the additional measurement. Signed is the correct binary log odds. Robust takes the lesser correct log odds over both distractors before averaging. Worst is the maximum correct-token loss in each group of eight, then averaged. Flips count changed verdicts among pairs with two valid verdict tokens. Wins and complete groups require beating the whole vocabulary.",
        "",
        "| File | Crossed | Response | Signed | Robust | Worst | Wins /64 | Groups /8 | Flips | Valid pairs /32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "Subtract the threshold-only response from the value-only response within each check name. The intervals use 2,000 resamples of eight names.",
        "",
        "| File | Difference | 95% interval |",
        "|---|---:|---|",
        *gaps,
        "",
    ]


def rank_subsets(profiles, exchanges, expected):
    if set(profiles) != set(exchanges) or any(len(x) != 8 for x in profiles.values()):
        raise ValueError("Incomplete fitting names")
    counts = []
    for size in range(1, 9):
        total = robust = loss = same = 0
        for names in combinations(range(8), size):
            selected = []
            for j, sign in ((0, -1), (1, 1)):

                def score(k, j=j, sign=sign, names=names):
                    return sign * fmean(profiles[k][i][j] for i in names), exchanges[k]

                selected.append(min(exchanges, key=score))
            total += 1
            robust += selected[0] == expected[0]
            loss += selected[1] == expected[1]
            same += selected[0] == selected[1]
        counts.append((size, total, robust, loss, same))
    if counts[-1][2:4] != (1, 1):
        raise ValueError("Selection changed on the full set")
    return counts


def stability(xs, records, exchanges, choices):
    profiles = {}
    for k in exchanges:
        results = a.metrics(xs, records[k])
        profiles[k] = [
            [
                fmean(results[setting][i][j] for setting in (a.BOTH, a.VALUE))
                for j in (2, 3)
            ]
            for i in range(8)
        ]
    targets = [a.mask(choices[k]) for k in (a.BEST, a.WORST)]
    counts = rank_subsets(profiles, exchanges, targets)
    return [
        "Exploratory selection stability. Recompute both rankings for every nonempty subset of the eight fitting names, without consulting any check names. Count how often each ranking repeats its own full-set exchange and how often the two rankings agree with each other. Subsets overlap and cannot count as independent replications.",
        "",
        "| Names | Subsets | Same robust choice | Same loss choice | Rules agree |",
        "|---:|---:|---:|---:|---:|",
        *(row(*values) for values in counts),
        "",
    ]


def report():
    if not a.INPUTS.exists():
        return []
    xs = a.inputs()
    lines = [
        TITLE,
        "",
        "The [independent crossings](ACTIVATIONS.md#does-the-other-observation-replace-the-threshold) use 384 verified prompts. Only one digit of the unrelated observation changes within a comparison. In one setting the change crosses the relevant value alone, in another the threshold alone, and in a third both. The two single crossings change the extra value by two tenths. They differ in the distance between the target and the threshold. These are supplied first-token tests.",
        "",
    ]
    if a.BASE.exists():
        data = a.checked(a.BASE)[1]
        lines.extend(
            [
                "Original physical files before choosing any exchanges",
                "",
                *measurements(xs[a.N :], {k: v[a.N :] for k, v in data.items()}),
            ]
        )
    if a.FIT.exists():
        selections, records = a.checked(a.FIT)
        exchanges = a.exchanges(a.u.plans()[a.u.UNION])
        lines.extend(
            [
                "Fitting scores average the independent crossings with the extra measurement centered on the relevant value. The threshold-only setting had no role in the ranking. Each exchange drops one wide layer and restores another. Every candidate uses the same number of parameters.",
                "",
                "| Narrowed | Restored | Robust | Worst loss | Selection |",
                "|---:|---:|---:|---:|---|",
            ]
        )
        for key, pair in exchanges.items():
            rules = ", ".join(k for k, v in selections.items() if a.mask(v) == key)
            lines.append(
                row(
                    *pair,
                    *(f"{v:+.4f}" for v in a.stats(xs[: a.N], records[key])),
                    rules or "–",
                )
            )
        lines.append("")
        lines.extend(stability(xs[: a.N], records, exchanges, selections))
    if a.TEST.exists():
        selections, records = a.checked(a.TEST)
        labels = {**a.references(), **{k: a.mask(v) for k, v in selections.items()}}
        lines.extend(
            [
                "Reversible gates on the wide model. These measurements require separate verification on physical files.",
                "",
                *measurements(
                    xs[a.N :], {k: records[v][a.N :] for k, v in labels.items()}
                ),
            ]
        )
    from dense_axis_report import report as additional

    lines.extend(additional())
    return lines
