"""Aggregate the frozen gain comparison before and after a new 120B reference."""

import dense_scale_transfer_report as scoring
import dense_three_confirm as f
from dense_channel_report import table
from followups import row

g, t = f.g, f.t
TITLE = "**Does suppression travel to fresh problems?**"
NAMES = {
    t.REF: "2.98B",
    f.MIDDLE: "2.63B",
    f.c.BASE: "Pad",
    f.PRIMARY: "Both",
    f.REVERSE: "Back",
    f.MID: "Midpoint",
    f.SELECTED: "Selected",
    f.INVERSE: "Opposite",
}


def markers():
    yield f.CHOICE
    student = f.study().student()
    yield student.marker(f.c.RESET, t.DIRECT)
    yield f.study().teacher().marker(t.s.TEST)
    yield student.marker(f.c.RESET, t.LONG)


def summary(qs, mode, goal):
    student = f.study().student()
    if not student.marker(f.c.RESET, mode).exists():
        return []
    student.checked(f.c.RESET, mode)
    groups = [sorted({q.group for q in qs if q.kind == kind}) for kind in t.KINDS]
    if list(map(len, groups)) != [8] * 4:
        raise ValueError("Expected 32 problems")
    rows, compare, results = [], [], {}
    for key, name in NAMES.items():
        output = student.checked(key, mode)
        counts, scores = scoring.score(qs, output["rows"], t.KINDS)
        results[key] = scores
        ref = f.deployment(key)[1]
        rows.append(
            row(
                name,
                counts[1],
                *(len(scores[k]) for k in scoring.UNITS),
                f"{ref['parameters']:,}",
                f"{ref['bytes']:,}",
                f"{output['seconds']:.1f}",
                f"{sum(output['buffers'].values()):.1f}",
            )
        )
    data = [
        f"Fresh {mode} comparison with {student.reserve.LIMIT if mode == t.DIRECT else student.reserve.BUDGET} tokens available. These are raw correct counts on 384 questions, 192 premise changes, 96 groups of four and 32 groups of twelve. Restoring Pad reproduced its replies. Seconds measures timed generation. Buffers totals reported MiB on the GB10.",
        "",
        *table(
            "File/Valid/Correct/Reversals/Four/Twelve/Parameters/Bytes/Seconds/Buffers",
            rows,
            1,
        ),
    ]
    if goal is None:
        return data
    groups_report = g.m.grouped
    retained = [row("120B", *(len(goal[u]) for u in scoring.UNITS))]
    for k, values in results.items():
        retained.append(
            row(NAMES[k], *(len(values[u] & goal[u]) for u in scoring.UNITS))
        )
    for k, control in ((f.PRIMARY, f.REVERSE), (f.SELECTED, f.INVERSE)):
        for base in [
            f.c.BASE,
            control,
            *([f.MID] if k == f.SELECTED else []),
            f.MIDDLE,
            t.REF,
        ]:
            for u in scoring.UNITS[:3]:
                left = results[base][u] & goal[u]
                right = results[k][u] & goal[u]
                stat = groups_report.describe(
                    groups_report.change(groups, left, right, goal[u])
                )
                compare.append(
                    row(
                        NAMES[k],
                        NAMES[base],
                        "four" if u == "both" else u,
                        len(right - left),
                        len(left - right),
                        *stat[-3:],
                    )
                )
    return [
        *data,
        "Retained teacher successes. The change table compares only these successes and resamples whole problems within each family to obtain a central 95% range.",
        "",
        *table("File/Answers/Reversals/Four/Twelve", retained, 1),
        *table("Edit/Reference/Unit/Gained/Lost/Net/Low/High", compare, 3),
    ]


def report():
    if not f.CHOICE.exists():
        return []
    data = [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-suppression-travel-to-fresh-problems). "
        + f"The two earlier panels selected a Reader strength of {f.locked()} before the draw. Opposite reverses its sign. Both and Back compare the original suppression and its reversed sign at unit strength. No teacher answers enter inference.",
        "",
    ]
    if not f.SEAL.is_file():
        return data
    qs = f.questions()
    teacher = f.study().teacher()
    goal = None
    if teacher.marker(t.s.TEST).exists():
        goal = scoring.score(qs, teacher.checked(t.s.TEST)["rows"], t.KINDS)[1]
    return [*data, *summary(qs, t.DIRECT, goal), *summary(qs, t.LONG, goal)]
