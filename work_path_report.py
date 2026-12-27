"""Aggregate effects by model, seed and literal-answer availability."""

from statistics import mean

import work_path as w
from condition_report import interval
from followups import row
from width_study import read


def effects(rows, column):
    return [
        (a[column] + b[column]) / 2 for a, b in zip(rows[::2], rows[1::2], strict=True)
    ]


def tables(record):
    rows = []
    components = []
    chosen = max(
        (key for key in w.SITES if not key.startswith("all ")),
        key=lambda k: mean(
            effects(record["effects"]["parent"][0], 3 + list(w.SITES).index(k))
        ),
    )
    for model, panels in record["effects"].items():
        title = w.LABELS[model]
        for i, values in enumerate(panels):
            profiles = record["panels"][i]
            for condition in ("All", "Printed", "Absent"):
                group = [
                    v
                    for v, (_, seen) in zip(values, profiles, strict=True)
                    if condition == "All" or seen == (condition == "Printed")
                ]
                if not group:
                    continue
                rows.append(
                    row(
                        title,
                        i + 1,
                        condition,
                        len(group),
                        sum(v[0] > 0 for v in group),
                        sum(v[1] < 0 for v in group),
                        sum(v[2] < 0 for v in group),
                        f"{mean(x - y for x, y, *_ in group):+.2f}",
                        f"{mean(x - z for x, _, z, *_ in group):+.2f}",
                    )
                )
            columns = [effects(values, j) for j in range(3, 3 + len(w.SITES))]
            picked = columns[list(w.SITES).index(chosen)]
            components.append(
                row(
                    title,
                    i + 1,
                    len(picked),
                    *(f"{mean(col):+.2f}" for col in columns),
                    interval(picked),
                )
            )
    return chosen, rows, components


def report():
    if not w.DEST.exists():
        return []
    chosen, rows, components = tables(w.validate(read(w.DEST)))
    return [
        "### Which layers carry a changed working prefix into the answer?",
        "",
        "Use [two new panels](ACTIVATIONS.md#which-layers-carry-a-changed-working-prefix-into-the-answer) of arithmetic and coordinate pairs. Both 3.22B replies must reach 384 working tokens. Score the last digit after supplying the common leading digits. The original and narrower native models see the same 3.22B work. Printed means the complete answer already appeared as a number in that work. A number at the very end might be incomplete and is excluded.",
        "",
        "Own counts questions preferring the correct last digit. Paired and Other count preferences for the opposite digit after substituting the opposite question’s work or work from another pair. A positive shift is the mean decrease in the correct digit’s advantage in logits. This forced choice measures sensitivity to the supplied text. It does not establish the ability to compute or generate the answer unaided.",
        "",
        "| Model | Panel | Answer | Questions | Own | Paired | Other | Paired shift | Other shift |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Replace only the indicated outputs at the response markers and common leading digits. Work and question tokens stay fixed. Attention and feed-forward (MLP) are tested separately in each layer range. The strongest regional mean shift on panel 1 of the 3.22B model was {chosen}. The interval column follows that single site across all models, resampling whole pairs 2,000 times. Panel 2 tests the selection on separate examples. Effects may interact and cannot be added.",
        "",
        "| Model | Panel | Pairs | Early attention | Early MLP | Middle attention | Middle MLP | Late attention | Late MLP | All attention | All MLP | Selected 95% interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *components,
        "",
    ]
