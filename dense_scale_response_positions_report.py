"""Attribute first-token changes to earlier inputs, the last position and their interaction."""

import dense_scale_factor_patch_report as base
import dense_scale_response_positions as pos
from dense_channel_report import table
from dense_joint_report import retained
from followups import row

TITLE = "**Does the last position explain how the exported edit changes a decision?**"
STATES = ("zero", "earlier", "last", "full")
p = pos.p


def changes(margins, winners):
    score = [[b - a for a, b in zip(margins[0], v, strict=True)] for v in margins[1:]]
    early, last, total = score
    energy = sum(x * x for x in total)
    if not energy > 0:
        raise ValueError("No score change")

    def error(est):
        return sum((x - y) ** 2 for x, y in zip(est, total, strict=True)) / energy

    counts = [0] * 4
    for a, b, c, d in zip(*winners, strict=True):
        if a != d:
            counts[2 * int(b == d) + int(c == d)] += 1
    return [
        error(early),
        error(last),
        error([x + y for x, y in zip(early, last, strict=True)]),
    ], counts


def evaluate(qs, states, teacher):
    margins, winners, results = [], [], {}
    for name, rows in zip(STATES, states, strict=True):
        offsets = []
        proposed = []
        hits = []
        for q, v in zip(qs, rows, strict=True):
            yes, no = p.a.SYMBOLS[q.code]
            offsets.append(v[yes] - v[no])
            proposed.append(v[10])
            hits.append(
                v[10]
                == p.tr.c.trace.x.TARGETS[yes if p.response(q, q.answer) > 0 else no]
            )
        margins.append(offsets)
        winners.append(proposed)
        results[name] = base.tally(qs, hits)
    losses = []
    for name, sets in results.items():
        for unit, before, after, goal in zip(
            ("answer", "reversal", "four"), results["zero"], sets, teacher, strict=True
        ):
            losses.append((name, unit, len(goal), *retained(before, after, goal)))
    return changes(margins, winners), losses


def target(panel, qs):
    if panel == "train":
        return base.teacher(qs, pos.d.solve.t.checked(pos.d.solve.t.s.TRAIN)["rows"])
    old, rows, _ = base.old.references(panel)
    if [(q.uid, q.prompt) for q in qs] != [(q.uid, q.prompt) for q in old]:
        raise ValueError("Mismatched prompts")
    return base.teacher(qs, rows)


def report():
    done = [m for m in pos.EDITS if pos.marker(m, pos.LATE).is_file()]
    if not done:
        return []
    records = []
    outcomes = []
    for m in done:
        early, last = [pos.checked(m, k) for k in (pos.EARLY, pos.LATE)]
        keep = []
        for name in pos.tr.PANEL:
            qs = pos.tr.questions(name)
            i = p.offset(name)
            states = [
                [r[arm] for r in rec[i : i + len(qs)]]
                for rec, arm in ((last, 0), (early, 2), (last, 2), (early, 0))
            ]
            (errors, counts), moves = evaluate(qs, states, target(name, qs))
            if name != "train":
                keep.append(errors[1] < errors[0])
            records.append(
                row(m, name, *(f"{v:.5f}" for v in errors), sum(counts), *counts)
            )
            outcomes.extend(row(m, name, *x) for x in moves)
        if m == pos.d.solve.AIM:
            verdict = "passed" if len(keep) == 2 and all(keep) else "failed"
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#where-does-the-teacher-guided-rotation-change-a-decision). Each exchange matches the same prompt across the two loaded files at layer 22. Earlier keeps only the impact on previous positions. Last keeps only the final prompt position. Errors compare either component or their sum with the full change in the difference between the two requested scores, divided by the full change’s squared magnitude.",
        "",
        f"Aim {verdict} the predicted error ordering on the two development draws. Of the first tokens changed by the full edit, how often does neither intervention, only Last, only Earlier or either on its own reproduce the full winner?",
        "",
        *table(
            "File/Panel/Earlier error/Last error/Sum error/Changed/Neither/Last/Earlier/Either",
            records,
            2,
        ),
        "Compared with Zero among the 120B teacher's correct responses. The full vocabulary winner must be correct. These diagnostics do not count as generated responses.",
        "",
        *table(
            "File/Panel/Positions/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            outcomes,
            4,
        ),
    ]
