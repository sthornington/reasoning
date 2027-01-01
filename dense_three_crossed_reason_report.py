"""Separate absolute reasoning scores from agreement with the teacher's easier items."""

import dense_three_crossed_report as cross
import dense_three_crossed_thinking as exam
from dense_channel_report import table
from followups import row

data, trial, local = exam.data, exam.trial, exam.local
TITLE = "**Does more teacher deliberation change which student looks strongest?**"
ANCHOR = "does-more-teacher-deliberation-change-which-student-looks-strongest"


def milestones():
    yield exam.DEST


def counts(direct, long, right):
    return (
        len(right),
        len(direct & right),
        len(long & right),
        len(long - right),
        len(direct & long & right),
        len((long - direct) & right),
        len((direct - long) & right),
        len(right - direct - long),
    )


def constant(qs, polarity):
    if polarity not in (0, 1):
        raise ValueError("Expected binary answer")
    return [[q.uid, data.s.CODES[q.code][polarity], 1, True, None] for q in qs]


def measure(qs, answers):
    if len(qs) != data.N or any(len(v) != len(qs) for v in answers.values()):
        raise ValueError("Incomplete teacher comparison")
    scores = {a: cross.measure(qs, v)[0] for a, v in answers.items()}
    changes, comparison = [], []
    for k in cross.UNITS:
        d, h = scores["direct"][k], scores["long"][k]
        for kind in ("all", *data.panel.FAMILIES):

            def select(items, kind=kind):
                return items if kind == "all" else {i for i in items if i[0] == kind}

            first, second = select(d), select(h)
            changes.append(
                row(
                    kind,
                    k,
                    len(first),
                    len(second),
                    len(first & second),
                    len(second - first),
                    len(first - second),
                )
            )
            if kind != "all" and k not in ("answer", "both"):
                continue
            for a, items in scores.items():
                if a in ("direct", "long"):
                    continue
                comparison.append(
                    row(kind, k, a, *counts(first, second, select(items[k])))
                )
    return changes, comparison


def report():
    if not exam.DEST.exists():
        return []
    qs = data.questions()
    straight = data.reference().checked()["rows"]
    slower = exam.stage().checked(exam.EXAM)["rows"]
    req = exam.requests(qs, straight)
    if [q.uid for q in req] != [x[0] for x in slower]:
        raise ValueError("Mismatched teacher records")
    answers = {}
    timing = []
    for mode, rows, limit in (("direct", straight, 24), ("long", slower, 768)):
        answers[mode] = [
            [q.uid, text.strip() if done else "", n, done, mode]
            for q, (_, text, n, done, *_) in zip(qs, rows, strict=True)
        ]
        timing.append(
            row(
                mode,
                limit,
                len(rows),
                sum(x[3] for x in rows),
                sum(len(x) == 5 and x[4] == "limit" for x in rows),
                f"{sum(x[2] for x in rows) / len(rows):.2f}",
            )
        )
    answers.update({"yes": constant(qs, 0), "no": constant(qs, 1)})
    for z, order in [
        (trial.stage(), trial.ORDER),
        (local.stage(local.CROSS), local.fit.ORDER),
    ]:
        z.checked(trial.PANEL, order[-1])
        for a in order[:-1]:
            if a in answers:
                raise ValueError("Ambiguous student name")
            raw = z.checked(trial.PANEL, a)[0]
            answers[a] = cross.prev.direct.score.bridge.decode(qs, raw)
    changes, comparison = measure(qs, answers)
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Identical questions with two inference budgets for the 120B teacher. The direct comparison has equal limits. Long allows extra reasoning and a different answer format. The students used their frozen 24-token answers throughout. Limit counts forced endings of the reasoning phase. Mean is the average charge per question.",
        "",
        *table("Mode/Cap/Questions/Finished/Limit/Mean", timing, 1),
        "Teacher successes by task and question grouping. New and Lost compare Long with Direct.",
        "",
        *table("Task/Unit/Direct/Long/Shared/New/Lost", changes, 2),
        "Right counts all correct student decisions. Direct and Long count teacher successes retained. Missed counts Long successes the student lost. Shared, New, Lost and Neither partition Right by which teacher mode succeeded. The yes and no controls follow the supplied answer code but ignore the evidence. Zero is the instrumented Late control.",
        "",
        *table(
            "Task/Unit/File/Right/Direct/Long/Missed/Shared/New/Lost/Neither",
            comparison,
            3,
        ),
    ]
