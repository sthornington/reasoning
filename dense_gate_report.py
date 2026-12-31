"""Physical single-channel interventions scored on decisions rather than continuations."""

import dense_copy_report as audit
import dense_gate_decision as d
from followups import row

t = d.t


def interaction(counts):
    """Change from deleting row 0 with neighbors present versus absent."""
    with_others = counts["row"] - counts[d.BASE]
    alone = counts["whole"] - counts["rest"]
    return with_others, alone, alone - with_others


def panel(name):
    ready = [a for a in d.CASES if d.marker(a, name).is_file()]
    if not ready:
        return []
    teachers = audit.teachers(name)
    rows, costs, losses, cross = [], [], [], []
    outcomes = {}
    for arm in ready:
        cfg, data, res = d.checked(arm, name)
        results = outcomes[arm] = audit.scores(name, res)
        for key, (hits, groups) in results.items():
            x, y = outcomes[d.BASE][key]
            rows.append(
                row(
                    key,
                    arm,
                    len(hits),
                    len(hits - x),
                    len(x - hits),
                    len(groups),
                    len(groups - y),
                    len(y - groups),
                )
            )
            for cap, classes in teachers.items():
                correct, complete = classes[key]
                losses.append(
                    row(
                        key,
                        arm,
                        cap,
                        len(correct),
                        len(correct - hits),
                        len(complete),
                        len(complete - groups),
                    )
                )
        costs.extend(audit.ref.expense(d.WIDE, arm, cfg, data, name))
    if {d.BASE, "row", "rest", "whole"} <= outcomes.keys():
        for task in outcomes[d.BASE]:
            for i, label in enumerate(("Items", "Groups")):
                counts = {a: len(values[task][i]) for a, values in outcomes.items()}
                cross.append(row(task, label, *interaction(counts)))
    return [
        "A complete answer must pass the original scoring rule. Gains and losses compare with intact wide Dual. Spare2 removes every channel of the first group except 2. Rest spares 0 instead. The model and adapter occupy their original bytes.",
        "",
        "| Task | Edit | Correct | Gained | Lost | Groups | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "The signed changes below measure the effect of removing row 0. Difference subtracts the change when the neighbors are present from the change when they are absent.",
                "",
                "| Task | Unit | Neighbors present | Neighbors absent | Difference |",
                "|---|---|---:|---:|---:|",
                *cross,
                "",
            ]
            if cross
            else []
        ),
        "Teacher losses count previously solved items and groups at the indicated token budget.",
        "",
        "| Task | Edit | Teacher cap | Teacher | Lost | Teacher groups | Groups lost |",
        "|---|---|---:|---:|---:|---:|---:|",
        *losses,
        "",
        "The runner holds three temporary 11,151,360-byte host arrays to verify the edit and the restoration. The native buffer counts below exclude these diagnostic copies.",
        "",
        *audit.ref.cost_table(costs),
    ]


def report():
    lines = panel(t.BOUND) + panel(t.TRANSFER)
    if not lines:
        return []
    return [
        "**Does the channel matter on complete decisions?** [Change the same physical gate rows](ACTIVATIONS.md#does-the-single-channel-result-carry-over-to-complete-decisions) in device memory before generation. Read back the entire gate matrix before and after generation and on reversal. Intact and restore must replay all responses from the ordinary runner. Each condition requires an exact second pass in reverse order.",
        "",
        *lines,
    ]
