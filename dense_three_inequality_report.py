"""Measure complete comparison transfer and losses on matched teacher groups."""

import dense_three_inequality_trial as m
import dense_three_order_report as old
from dense_channel_report import table
from followups import row
from width_study import read

f = m.fit
TITLE = "**Does the comparison direction transfer to unseen wording?**"
ANCHOR = "does-the-comparison-direction-transfer-to-unseen-wording"
WORDS = ("Familiar", "Above or below", "Lower with negation", "More with negation")


def milestones():
    yield m.data.REF
    for c in f.f.CUTS:
        yield m.trial.marker(c)


def hits(qs, raw):
    if len(qs) != m.data.N or len(raw) != len(qs):
        raise ValueError("Missing answers")
    exact = old.first.outcomes(qs, raw)[1]
    signs = {
        i
        for i, (text, _) in enumerate(raw)
        if text.strip().split()[:1] == qs[i]["gold"].split()[:1]
    }
    return signs, exact


def groups(hits):
    if not hits <= set(range(m.data.N)):
        raise ValueError("Unknown record")
    return {i for i in range(0, m.data.N, 4) if all(i + j in hits for j in range(4))}


def summaries(c, a, score, base, teacher):
    signs, exact = score
    fours = groups(exact)
    signed = groups(signs)
    original = groups(base)
    target = groups(teacher)
    rows = []
    for i, label in enumerate(WORDS):
        part = {j for j in range(m.data.N) if j // 4 % 4 == i}
        rows.append(
            row(
                c,
                a,
                label,
                len(signs & part),
                len(exact & part),
                len(signed & part),
                *old.first.tools.prior.retention(
                    original & part, fours & part, target & part
                ),
            )
        )

    def combined(full, both):
        return {
            j
            for j in range(0, m.data.N, 32 if both else 16)
            if all(j + d in full for d in range(0, 32 if both else 16, 4))
        }

    totals = []
    for both in (False, True):
        totals.append(
            row(
                c,
                a,
                "24" if both else "48",
                *old.first.tools.prior.retention(
                    *[combined(x, both) for x in (original, fours, target)]
                ),
            )
        )
    return rows, totals


def collect():
    qs = m.data.exam()
    teacher = m.data.teacher().checked()["rows"]
    score = hits(qs, [(text, done) for _, text, _, done in teacher])
    ref = score[1]
    rows, totals = summaries("120B", "direct", score, ref, ref)
    costs = []
    for c in f.f.CUTS:
        if not m.trial.marker(c).exists():
            continue
        raw = m.verify(c)
        z = m.trial.stage(c)
        model = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]
        for a in f.ORDER[:-1]:
            outcome = hits(qs, [(text, ids[-1] == 2) for ids, text in raw[a]])
            if a == f.BASE:
                base = outcome[1]
            first, second = summaries(c, a, outcome, base, ref)
            rows.extend(first)
            totals.extend(second)
            _, _, sec, rss = z.checked(m.PANEL, a)
            costs.append(
                row(
                    c,
                    a,
                    model["bytes"] + f.head(c, a).stat().st_size,
                    f"{sec:.2f}",
                    f"{rss:.1f}",
                )
            )
    return rows, totals, costs


def report():
    if not m.data.REF.exists():
        return []
    rows, totals, costs = collect()
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Each wording has 192 replies from 24 new subjects under two record orders, both directions of the question and two observations across a fixed cutoff. Signs checks just the first word. Exact requires evidence and termination. Four signs and Four exact require all four responses for a subject and order. Gains and losses compare with Full on the four-response groups solved by the direct teacher.",
        "",
        *table(
            "File/Write/Wording/Signs/Exact/Four signs/Four exact/Teacher/Kept/Missed/Gained/Lost",
            rows,
            3,
        ),
        "Require all four phrasings in one record order for each of 48 subject and order combinations. Then require both orders for each of 24 subjects. Repeated records are related.",
        "",
        *table("File/Write/Units/Exact/Teacher/Kept/Missed/Gained/Lost", totals, 2),
    ]
    if costs:
        out.extend(
            [
                "Complete deployments, generation time including repeats and peak host process memory. Comparison signals and rollback checked across all files.",
                "",
                *table("File/Write/Bytes/Seconds/RSS MiB", costs, 2),
            ]
        )
    return out
