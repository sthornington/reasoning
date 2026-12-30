"""Publish paired changes for each deadline and each independently run student."""

import dense_rule_deadline as m
import dense_start_report as start
import dense_turn
from followups import row
from width_study import read

d, g = start.d, m.g
TITLE = "### What if the teacher also reserves time for its answer?"


def classify(qs, answers, rows):
    classes = {k: set() for k in ("correct", "wrong name", "other", "unfinished")}
    for i, (q, answer, record) in enumerate(zip(qs, answers, rows, strict=True)):
        if not record[3]:
            kind = "unfinished"
        elif answer == q.answer.casefold():
            kind = "correct"
        elif answer in (x.casefold() for x in q.names):
            kind = "wrong name"
        else:
            kind = "other"
        classes[kind].add(i)
    return classes


def children(panel):
    for arm in d.ref.ARMS:
        if d.ref.marker(arm).exists():
            yield arm, d.ref.checked(arm, panel)[1]
    for arm in (d.w.m.FULL, d.w.m.OTHER):
        if d.rules.marker(arm).exists():
            yield arm, d.rules.checked(arm, panel)[1]
    for study in (d.w, dense_turn):
        for arm in study.ARMS:
            if d.marker(d.RULES, arm, study).exists():
                yield arm, d.checked(d.RULES, arm, panel, study)[1]


def matched(panel, primary, secondary):
    a, b = (start.measure(d.RULES, panel, x) for x in (primary, secondary))
    rows = []
    for arm, answers in (("120B reserved", secondary), *children(panel)):
        scores = start.measure(d.RULES, panel, answers)
        for k, values in scores.items():
            rows.append(
                row(
                    arm,
                    k,
                    len(values),
                    len(a[k]),
                    len(a[k] & values),
                    len(b[k]),
                    len(b[k] & values),
                    len((b[k] - a[k]) & values),
                    len((a[k] - b[k]) & values),
                )
            )
    return [
        "Original and reserved give the two teacher denominators. The next column in each case gives the number also solved by the row model. New only and old only count overlap with teacher successes unique to the indicated deadline. Count and equivalent measure pairs. Groups require all four decisions.",
        "",
        "| Model | Test | Solved | Original | Kept | Reserved | Kept | New only | Old only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not g.TEACHER.exists():
        return []
    panel = g.study()
    a = g.teacher(panel)
    primary = classify(panel[0], a, read(g.TEACHER)["data"]["rows"])
    parts = [
        TITLE,
        "",
        f"On 224 questions the teacher had {len(primary['correct'])} correct names, {len(primary['wrong name'])} incorrect names from the offered list, {len(primary['other'])} other completed replies and {len(primary['unfinished'])} unfinished replies. The [timing control](ACTIVATIONS.md#how-much-does-reserving-a-final-answer-change-the-teacher-comparison) gives the same teacher the student rule of 741 work positions, a three-token boundary and 24 final positions when it has yet to finish work. The original comparison remains in force.",
        "",
    ]
    if not m.DONE.exists():
        return parts + ["The matched teacher comparison is pending.", ""]
    answers, data = m.checked(panel)
    secondary = classify(panel[0], answers, data["rows"])
    recovered = len(primary["unfinished"] & secondary["correct"])
    lost = len(primary["correct"] - secondary["correct"])
    return parts + [
        f"The rerun recovered {recovered} unfinished questions and lost {lost} original successes. It used {sum(r[2] for r in data['rows']):,} generated or supplied positions in {sum(data['seconds']):,.2f} seconds. Each run had its own decoding path.",
        "",
        "| Original outcome | Total | Now correct | Wrong name | Other | Unfinished |",
        "|---|---:|---:|---:|---:|---:|",
        *(
            row(k, len(items), *(len(items & v) for v in secondary.values()))
            for k, items in primary.items()
        ),
        "",
        *matched(panel, a, answers),
    ]
