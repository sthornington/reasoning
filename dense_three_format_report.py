"""Audit answer codes separately, on both inspected and unseen problems."""

import dense_three_bridge_report as br
import dense_three_format_tools as tools
import dense_three_format_trial as trial
import dense_three_route_fit_report as route
import dense_three_transfer_report as transfer
from dense_channel_report import table
from followups import row

edit, b = trial.edit, trial.b
TITLE = "**Does the shorter student know the answer in the wrong format?**"


def milestones():
    yield edit.READY
    yield tools.stage().marker(edit.RESET)
    for panel in (trial.SHORT, trial.LONG):
        yield trial.marker(panel, edit.RESET)


def codes(qs, items):
    allowed = {
        key: {edit.boundary.LABELS[v] for v in pair}
        for key, pair in b.t.s.CODES.items()
    }
    totals = {name: [0] * 5 for name in allowed}
    for q, (tok, text) in zip(qs, items, strict=True):
        rec = totals[q.code]
        valid = tok[-1] == 2 and br.scoring.response(q, text) != 0
        rec[0] += 1
        rec[1] += tok[0] in allowed[q.code]
        rec[2] += tok[0] == edit.boundary.LABELS[q.answer]
        rec[3] += valid
        rec[4] += tok[0] in (allowed["ab"] if q.code == "word" else allowed["word"])
    return totals


def generated(panel):
    if not trial.marker(panel, edit.RESET).is_file():
        return []
    trial.checked(panel, edit.RESET)
    dataset = b.confirm if panel == trial.SHORT else transfer.d.stage()
    qs = dataset.questions()
    teacher = dataset.study().teacher()
    ref = None
    if teacher.marker(b.t.s.TEST).exists():
        ref = br.scoring.score(qs, teacher.checked(b.t.s.TEST)["rows"], b.t.KINDS)[1]
    answers, formats, retained, views, losses = [], [], [], [], []
    for arm in edit.ORDER[:-1]:
        items, sec, _ = trial.checked(panel, arm)
        valid, cut, hits = br.score(qs, br.decode(qs, items), None)
        answers.append(
            row(
                arm,
                valid,
                cut,
                *(len(hits[k]) for k in br.scoring.UNITS),
                f"{1000 * sec / (len(items) + len(b.d.source.repeats(len(items)))):.2f}",
            )
        )
        detail = codes(qs, items)
        if arm == edit.BASE:
            before = hits
        for code, values in detail.items():
            first = {u for u in before["both"] if u[1] == code}
            after = {u for u in hits["both"] if u[1] == code}
            formats.append(
                row(
                    arm,
                    code,
                    *values,
                    len(after),
                    len(after - first),
                    len(first - after),
                )
            )
        if ref is not None:
            shared = {k: hits[k] & ref[k] for k in br.scoring.UNITS}
            retained.append(row(arm, *(len(shared[k]) for k in br.scoring.UNITS)))
            losses.append(
                row(
                    arm,
                    *(
                        v
                        for k in br.scoring.UNITS
                        for v in (
                            len(shared[k] - before[k]),
                            len((before[k] & ref[k]) - shared[k]),
                        )
                    ),
                )
            )
        if panel == trial.LONG:
            views.append(row(arm, *transfer.counts(hits["both"])[:4]))
    return [
        f"Independent answers on the {panel} panel of {len(qs)} prompts. Base and rollback matched the double-strength stopping file exactly. The word correction uses no answer labels. Timing includes repeats.",
        "",
        *table(
            "File/Valid/Cutoff/Answers/Reversals/Four/Twelve/ms per request", answers, 1
        ),
        "Word denotes YES and NO. The other instructions use A and B with opposite meanings. Wrong code counts starting in the other alphabet. Four requires four correct and complete answers. Gains and losses compare complete sets against Base.",
        "",
        *table(
            "File/Code/N/Allowed first/Correct first/Valid/Wrong code/Four/Gained/Lost",
            formats,
            2,
        ),
        *table("File/Familiar/Words/Structure/All", views, 1),
        *(
            [
                "Teacher successes retained and movements relative to Base within those successes.",
                "",
                *table("File/Answers/Reversals/Four/Twelve", retained, 1),
                *table(
                    "File/Answers gained/Lost/Reversals gained/Lost/Four gained/Lost/Twelve gained/Lost",
                    losses,
                    1,
                ),
            ]
            if ref is not None
            else []
        ),
    ]


def report():
    if not edit.READY.exists():
        return []
    mean, drift, gap = edit.checked(verify=True)["stats"]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-shorter-student-know-the-answer-in-the-wrong-format). "
        f"On training activations the stored unit correction increased the two word logits by {mean:.4f} on average. The largest predicted change on protected positions was {drift:.5f}. The maximum predicted change in the difference between YES and NO was {gap:.6f}. These estimates hold the final normalization fixed.",
        "",
        *generated(trial.SHORT),
        *generated(trial.LONG),
        *route.evidence_rows("19 blocks after word repair", tools.stage(), edit.ORDER),
    ]
