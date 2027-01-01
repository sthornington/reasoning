"""Separate a stale rule projection from evidence selection and unassisted generation."""

from collections import Counter

import dense_three_answer_layout_report as previous
import dense_three_command_fit_report as tools
import dense_three_direction as study
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does the student compare in the requested direction?**"
ANCHOR = "does-the-student-compare-in-the-requested-direction"
audit = isolated(tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.f.cap.CUTS:
        yield study.marker(c)
        yield study.assisted(c)
        yield study.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield study.sessions.test.marker(c, p)


def measure(q, gold, seq, reply, t):
    answer, _, mag = previous.prior.labels(gold)
    threshold = q.get("threshold", 7.0)
    _, _, limit = previous.prior.labels((*gold[:3], threshold))
    ev = t[0]
    a, b = ev[9:11]
    left = tuple(seq[a : a + 3]) == limit
    right = tuple(seq[b : b + 3]) == mag
    matched = left and right and threshold != gold[-1]
    rule = (ev[13] > 0) == q["above"]
    signed = {ev[4], ev[5]} == {study.diag.YES, study.diag.NO}
    correct = ev[4] == answer
    if ev[4] != reply[0][0]:
        raise ValueError("Unreproduced assisted verdict")
    v = previous.prior.measure(gold, seq, reply, t)
    v.update(
        {
            "ref": int(left),
            "value": int(right),
            "located": int(left and right),
            "same": int(a == b),
            "non_tie": int(matched),
            "rule": int(rule),
            "observed": int(matched and correct),
            "aligned": int(matched and signed and correct == rule),
            "equal": int(threshold == gold[-1]),
        }
    )
    return v


def results(c):
    data = study.probe_check(c)
    _, gold, _ = study.diag.cases(c)
    z = study.layout.trial.engine.stage(c)
    qs = [q for _, bench in z.s.PANELS for q in bench.panel()]
    rows = []
    for a in study.ORDER[:-1]:
        ids, replies, traces = data[a][:3]
        sums = {k: Counter() for k in ("search", "read", "total")}
        for q, g, seq, item, t in zip(qs, gold, ids, replies, traces, strict=True):
            v = measure(q, g, seq, item, t)
            sums["read" if g[0] == "read" else "search"].update(v)
            sums["total"].update(v)
        for group, counts in sums.items():
            rows.append(
                row(
                    a,
                    group,
                    *(
                        counts[k]
                        for k in (
                            "n",
                            "rule",
                            "ref",
                            "value",
                            "same",
                            "located",
                            "equal",
                            "non_tie",
                            "observed",
                            "aligned",
                            "correct",
                            "pair",
                            "valid",
                            "all",
                        )
                    ),
                )
            )
    return rows


def report():
    cuts = [c for c in study.f.cap.CUTS if study.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Names starts from the three-row layout repair with longer names. Direction refits one 8,448-coefficient row that reads the requested direction of comparison. Reverse negates only that row. The direction labels come from 384 synthetic openings. No tool session or held-out answer enters the fit.",
        "",
    ]
    for c in cuts:
        info = study.checked(c)
        out.extend(
            [
                f"**{c}**. Correct directions on 384 held synthetic openings were {info['held'][study.BASE]} before refitting, {info['held'][study.FIT]} after and {info['held'][study.NEG]} with the sign reversed. Correct operations on 372 synthetic continuations with updated labels were {info['steps'][0]} originally, {info['steps'][1]} with the pooled row and {info['steps'][2]} with restored name rows. The pooled weights differed from a fresh fit by at most {info['gap']:.3g} per coefficient.",
                "",
            ]
        )
        if study.assisted(c).exists():
            out.extend(
                [
                    "Assisted generation with all evidence and the corrected sequence of operations supplied. Rule counts correct comparison directions. Limit and Value check the two selected spans. Same counts pointers choosing the same position. Located requires both spans to match by content. Equal counts all questions with equal numbers. Unequal restricts Located to unequal values. Within Unequal, Right counts correct first decisions and Aligned counts cases where reversing the direction flips the decision and the decision is correct exactly when the direction is correct. Verdict, Pair, Parsed and Complete use all cases and count correct verdicts, both output numbers, accepted answers and correct answers. Positions and detector values at the opening stayed fixed. Rollback reproduced every token and trace.",
                    "",
                    *table(
                        "Edit/Group/N/Rule/Limit/Value/Same/Located/Equal/Unequal/Right/Aligned/Verdict/Pair/Parsed/Complete",
                        results(c),
                        2,
                    ),
                ]
            )
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Names")
                for line in audit.tools(c)
            )
        panels = [p for p in tools.PANELS if study.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Independent reasoning controls on the same physical file, with rollback.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [line for p in panels for line in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
