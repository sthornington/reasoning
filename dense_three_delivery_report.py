"""Measure loss of signed information across the remaining transformer layers."""

from collections import defaultdict
from statistics import median

import dense_three_delivery as d
from dense_channel_report import table
from followups import row

TITLE = "**Does the decision survive the remaining layers?**"


def summarize(label, rows, valid):
    items = []
    if len(rows) != 384 or len(valid) != 384:
        raise ValueError("Missing delivery panel")
    for idx, (site, gain) in enumerate(d.CELLS):
        groups = defaultdict(list)
        shift = []
        for (q, correct, allowed, details), teacher in zip(rows, valid, strict=True):
            margin, token = details[idx]
            groups[q.group, q.code].append(
                (teacher, margin > 0, token in allowed, token == correct)
            )
            shift.append(margin - details[0][0])
        if len(groups) != 96 or any(len(v) != 4 for v in groups.values()):
            raise ValueError("Missing quartet")
        counts = [
            sum(r[0] and r[i] for vs in groups.values() for r in vs) for i in (1, 3)
        ]
        four = [
            sum(all(r[0] and r[i] for r in vs) for vs in groups.values())
            for i in (1, 3)
        ]
        legal = sum(r[2] for vs in groups.values() for r in vs)
        items.append(
            row(
                label,
                site,
                gain,
                counts[0],
                counts[1],
                legal,
                four[0],
                four[1],
                sum(z > 0 for z in shift),
                f"{median(map(abs, shift)):.3f}",
            )
        )
    return items


def report():
    if not d.READY.exists():
        return []
    cases = iter(zip(d.inputs(), d.checked(), strict=True))
    data = []
    for label, draw in d.t.r.DRAWS.items():
        qs = d.g.s.opening.draw(label)
        answers = draw.study().teacher().checked(d.t.r.tr.s.TEST)["rows"]
        rows = []
        teacher = []
        for q, record in zip(qs, answers, strict=True):
            seq, measured = next(cases)
            if seq[0] != d.b.LABELS[q.answer] or q.uid != record[0]:
                raise ValueError("Changed teacher or student order")
            rows.append((q, seq[0], seq[:2], measured))
            f = d.g.m.response
            teacher.append(record[3] and f(q, q.answer) == f(q, record[1]))
        data.extend(summarize(label, rows, teacher))
    if next(cases, None) is not None:
        raise ValueError("Trailing interventions")
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-decision-survive-the-remaining-layers). Give the unedited layout half the measured difference between Reader and Flip, only at the end of the prompt. Site zero is the control. Site 25 bypasses the remaining layers. Only site 13 uses the natural location. These tests predict the first token only. No gate is supplied the right answer.",
        "",
        "Pair and Right count teacher successes retained by comparing the two allowed tokens and by selecting from the entire vocabulary. Legal counts all valid opening labels out of 384. Pair four and Right four require retaining every teacher answer in a complete set. Toward counts increases in the correct margin on all 384. Size gives the median absolute margin change.",
        "",
        *table(
            "Draw/Site/Scale/Pair/Right/Legal/Pair four/Right four/Toward/Size", data, 1
        ),
    ]
