"""Measure decision changes caused by interchanging one factor of a product."""

import dense_three_gate_replay as r
from dense_channel_report import table
from followups import row

TITLE = "**Can the student read either record from the same values?**"
ANCHOR = "can-the-student-read-either-record-from-the-same-values"


def milestones():
    yield from (j.marker for j in r.data.jobs())
    yield r.marker(r.RESET)


def counts(qs, own, values):
    if len(qs) != len(own) or any(len(a) != len(qs) for a in values.values()):
        raise ValueError("Unmatched gate replay")
    other = r.opposite(qs)
    rows = []
    for kind in r.data.KINDS:
        for flip in (True, False):
            group = [
                i
                for i, q in enumerate(qs)
                if q.kind == kind and (q.answer != qs[other[i]].answer) == flip
            ]
            if len(group) != (192 if flip else 960):
                raise ValueError("Wrong switch coverage")
            before = {i for i in group if own[i] == qs[i].answer}
            for arm, reply in values.items():
                right = {i for i in group if reply[i] == qs[other[i]].answer}
                unchanged = sum(own[i] == reply[i] for i in group)
                both = before & right
                rows.append(
                    row(
                        kind,
                        "switch" if flip else "stable",
                        arm,
                        len(group),
                        len(before),
                        len(right),
                        len(both),
                        len(group) - unchanged,
                        sum(i < other[i] and other[i] in both for i in both),
                    )
                )
    return rows


def signs(qs, h):
    return [
        (
            ""
            if value == 0
            else ("YES" if value > 0 else "NO")
            if q.code == "word"
            else ("A" if value > 0 else "B")
        )
        for q, value in zip(qs, h, strict=True)
    ]


def answers(records):
    return [text.strip() if ids[-1] == 2 else "" for ids, text in records]


def report():
    *inputs, last = milestones()
    if not all(p.is_file() for p in inputs):
        return []
    qs = r.trial.stage(r.PANEL).cases.questions()
    factors = r.factors()
    natural = signs(qs, factors[2])
    signals = {arm: signs(qs, r.swap(arm, *factors)) for arm in r.ORDER}
    headers = "Family/Request/Swap/Trials/Original/Donor/Both/Changed/Two ways"
    lines = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Quiet on the earlier 2,304 questions. Change only the requested name. The recipient keeps the original prompt, and the donor is the matching question about the other name. Original counts correct unmodified responses to the recipient. Donor requires the donor’s answer after intervention. Both requires both to be correct on that trial. Changed counts any response change. Two ways requires Both in each direction and counts each unordered pair once.",
        "",
        "Measured layer 13 signals only. Gate and Value exchange one input to the product. Both copies the donor scalar, Roundtrip recomputes the recipient scalar and Undo uses the original. On switches, opposite directions of the gate and value swaps use the same two products in reverse order. Their donor scores therefore complement each other in the absence of ties.",
        "",
        *table(headers, counts(qs, natural, signals), 3),
    ]
    if last.exists():
        output = {
            arm: answers(r.stage(arm).checked(r.PANEL, arm)[0]) for arm in r.ORDER
        }
        lines.extend(
            [
                "Independent continuations after changing the first decision signal. Restoring the recipient exactly reproduced every reply and upstream signal. Swaps require paired inputs and remain diagnostic.",
                "",
                *table(headers, counts(qs, answers(r.source()[0]), output), 3),
            ]
        )
    return lines
