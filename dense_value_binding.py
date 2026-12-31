"""Post hoc matched month pairs within the separate operand-order trial."""

import dense_value_order as order
from followups import row

START = "**Did switching months still reverse the answer in the new wording?**"


def pairs(solved, reverse):
    return {
        i for i in solved if not i & 4 and i ^ 4 in solved and bool(i & 2) == reverse
    }


def design():
    rows = list(order.cases.cases())
    if len(rows) != 384:
        raise ValueError("Wrong operand panel")
    for i, q in enumerate(rows):
        v = rows[i ^ 4]
        if (
            q["reverse"] != bool(i & 2)
            or q["gold"] == v["gold"]
            or q["value"] == v["value"]
            or q["choice"] == v["choice"]
            or q["identity"] != v["identity"]
            or q["card"] != v["card"]
            or q["order"] != v["order"]
            or q["above"] != v["above"]
            or sum(a != b for a, b in zip(q["user"], v["user"], strict=True)) != 1
        ):
            raise ValueError("Unmatched month intervention")


def counts(k, score):
    return row(
        k,
        *(
            len(pairs(score[q], reverse))
            for q in ("correct", "solved")
            for reverse in (False, True)
        ),
    )


def report():
    if not any(
        order.marker(k, order.fit.CENTER).is_file()
        for k in order.trial.lesson.layout.FILES
    ):
        return []
    design()
    refs = order.panel.experiment().checked(order.teacher)[2]
    rows = [counts("120B " + b, refs[b]) for b in ("24", "768")]
    for k in order.trial.lesson.layout.FILES:
        for arm in order.ORDER:
            if order.marker(k, arm).is_file():
                rows.append(
                    counts(k + "/" + arm, order.stage(k).checked(arm)[2]["first"])
                )
    return [
        START
        + " Exploratory breakdown. Change only the month digit, keeping the two reports and question identical. Both answers must change correctly. Each column covers 96 pairs. Normal presents the reading first and reversed presents the cutoff first.",
        "",
        "| File | Normal verdicts | Reversed verdicts | Normal complete | Reversed complete |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]
