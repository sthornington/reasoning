"""Report signed effects when crossing the value or the threshold separately."""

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
