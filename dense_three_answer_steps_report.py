"""Aggregate assisted replies separately from successful autonomous sessions."""

from collections import Counter

import dense_three_answer_steps as s
import evidence_choice as e
from dense_channel_report import table
from followups import row

TITLE = "**Can the student answer when we supply only the next operation?**"
ANCHOR = "can-the-student-answer-when-we-supply-only-the-next-operation"
GROUPS = ("search", "both", "one", "reached", "read")


def milestones():
    for c in s.fit.cap.CUTS:
        yield s.marker(c)


def labels(truth):
    _, answer, card, value = truth
    mag = f"{value:.1f}"
    if not (
        len(card) == 3
        and card.isdigit()
        and len(mag) == 3
        and mag[1] == "."
        and float(mag) == value
        and answer in ("YES", "NO")
    ):
        raise ValueError("Unrecognized answer fields")

    def digits(x):
        return tuple(1048 + int(k) if k != "." else 1046 for k in x)

    return s.YES if answer == "YES" else s.NO, digits(card), digits(mag)


def measure(truth, ids, reply, trace):
    _, answer, card, value = truth
    expected, digits, mag = labels(truth)
    tokens, text = reply
    kind, parsed = e.task.action(text, tokens[-1] == 2)
    ok = kind == "answer"
    if ok:
        a, b, c = parsed.split()
        ok = a == answer and b == card and float(c) == value
    match_card = tuple(tokens[2:5]) == digits
    match_mag = tuple(tokens[6:9]) == mag
    first = trace[0]
    return Counter(
        {
            "n": 1,
            "verdict": int(tokens[0] in (s.YES, s.NO)),
            "correct": int(tokens[0] == expected),
            "card": int(match_card),
            "mag": int(match_mag),
            "pair": int(match_card and match_mag),
            "valid": int(kind == "answer"),
            "all": int(ok),
            "cardkey": int(tuple(ids[first[7] : first[7] + 3]) == digits),
            "magkey": int(tuple(ids[first[10] : first[10] + 3]) == mag),
            "sepkey": int(ids[first[8] + 1 : first[8] + 3] == [1032, 1032]),
            "flipped": int({first[4], first[5]} == {s.YES, s.NO}),
            "available": int(first[-2] >= s.probe.DETECT),
            "verdictstep": int(first[6] == 2),
        }
    )


def groups(truth, i, replay):
    if truth[0] == "read":
        return ("read",)
    return ("search", "both" if truth[0] == "both" else "one") + (
        ("reached",) if i in replay else ()
    )


def results(c, data=None):
    if data is None:
        data = s.checked(c)
    _, gold, replay = s.cases(c)
    slots, rows = [], []
    for arm in s.ORDER[:-1]:
        ids, replies, traces = data[arm][:3]
        totals = {key: Counter() for key in GROUPS}
        for i, (truth, seq, item, trace) in enumerate(
            zip(gold, ids, replies, traces, strict=True)
        ):
            sample = measure(truth, seq, item, trace)
            for group in groups(truth, i, replay):
                totals[group].update(sample)
        for group, counts in totals.items():
            if not counts["n"]:
                continue
            if arm == s.BASE:
                slots.append(
                    row(
                        c,
                        group,
                        *(
                            counts[k]
                            for k in (
                                "n",
                                "available",
                                "verdictstep",
                                "cardkey",
                                "magkey",
                                "sepkey",
                                "flipped",
                            )
                        ),
                    )
                )
            rows.append(
                row(
                    c,
                    arm,
                    group,
                    *(
                        counts[k]
                        for k in (
                            "n",
                            "verdict",
                            "correct",
                            "card",
                            "mag",
                            "pair",
                            "valid",
                            "all",
                        )
                    ),
                )
            )
    return slots, rows


def report():
    cuts = [c for c in s.fit.cap.CUTS if s.marker(c).exists()]
    if not cuts:
        return []
    out = [results(c) for c in cuts]
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The first schedule below repeats a training error. It selects operations 14 and 18 for the separators. The deployed decoder uses those two positions for additional name tokens and operation 6 for spaces. This is a control for the corrected schedule.",
        "",
        "These are assisted histories. Search supplies all required records for all 192 searches. Both and One divide those searches by number of required calls. Reached is the subset actually reached in order by the unaided student. Read uses the 48 controls. Every originally observed turn with this history was reproduced. The full natural replay also repeated after rollback.",
        "",
        "Before the first reply token, Open counts detector passes and Verdict counts selections of the verdict position before applying the detector. Card, Magnitude and Spaces test whether the three chosen input locations contain the right characters. Flipped counts an exchange of YES and NO when the direction of comparison is reversed with detector and step fixed.",
        "",
        *table(
            "File/Group/N/Open/Verdict/Card/Magnitude/Spaces/Flipped",
            [x for a, _ in out for x in a],
            2,
        ),
        "Detector activates the command head. Steps supplies only the position sequence. Both does both. Negate also reverses the comparison direction. No reply token is supplied. Verdict counts a YES or NO first token, Right a correct first token. Card and Magnitude measure exact characters at the prescribed output positions. Pair requires both. Parsed and Correct use the ordinary answer parser. None earn autonomous tool credit.",
        "",
        *table(
            "File/Intervention/Group/N/Verdict/Right/Card/Magnitude/Pair/Parsed/Correct",
            [x for _, b in out for x in b],
            3,
        ),
    ]
