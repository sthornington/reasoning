"""Separate endpoint cues from route composition and measure signed causal changes."""

from dense_three_group_screen import GROUP  # isort: skip

from itertools import product
from statistics import fmean

import dense_three_detour_trial as trial
import dense_three_tangent_report as earlier
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

data, fit, f = trial.data, trial.fit, trial.f
paired = earlier.paired.prior
cross = isolated(paired.earlier.base.earlier.cross)
cross.data = data
TITLE = "**Does the student connect flights or recognize a destination?**"
ANCHOR = "does-the-student-connect-flights-or-recognize-a-destination"
BOTH = "paired"


def milestones():
    yield data.READY
    yield data.DEST
    for cut in fit.CUTS:
        for p in trial.previous.WORDS:
            yield trial.previous.marker(p, cut, trial.RESET)
        for p in data.PANELS:
            yield trial.marker(p, cut, trial.RESET)
    yield trial.DEST


def subset(hits, kind):
    return {x for x in hits if x[0] == kind}


def contrasts(index, h, kind):
    """Compare one evidence change when it is relevant and when it is irrelevant."""
    out = []
    for n, axis, fixed, rule, code in product(
        range(8), range(2), range(2), range(2), data.s.CODES
    ):
        sign = (2 * rule - 1) * (-1 if code == "ba" else 1)

        def contrast(
            query, n=n, axis=axis, fixed=fixed, rule=rule, code=code, sign=sign
        ):
            i, j = [
                index[
                    kind,
                    n,
                    *((v, fixed) if axis == 0 else (fixed, v)),
                    query,
                    rule,
                    code,
                ]
                for v in (0, 1)
            ]
            return sign * (h[j] - h[i])

        out.append((contrast(axis), contrast(1 - axis)))
    return (
        fmean(x for x, _ in out),
        fmean(abs(y) for _, y in out),
        sum(x > abs(y) for x, y in out),
    )


def trace(z, p, index, kinds):
    old, yes, no = [z.checked(p, a)[1] for a in (fit.BASE, f.COMMON, f.REVERSE)]
    if len(old) != len(index):
        raise ValueError("Wrong number of responses")
    triples = list(zip(old, yes, no, strict=True))
    error = max(abs(y + n - 2 * x) for x, y, n in triples)
    if error > 2.0e-5:
        raise ValueError("Value perturbation did not reverse")
    rows = []
    for name, h in (
        (fit.BASE, old),
        ("increment", [(y - n) / 2 for _, y, n in triples]),
        (f.COMMON, yes),
    ):
        for kind in kinds:
            rel, irrelevant, count = contrasts(index, h, kind)
            rows.append(
                row(
                    p,
                    kind,
                    name,
                    f"{rel:.4f}",
                    f"{irrelevant:.4f}",
                    count,
                    f"{error:.2e}",
                )
            )
    return rows


def per_task(p, scores, kinds, arms):
    rows = []
    for kind in kinds:
        for a in arms:
            cur = scores[a]
            ref = scores[fit.BASE]
            one = subset(cur["answer"], kind)
            before = subset(ref["answer"], kind)
            changes = paired.earlier.interval(before, one)
            rows.append(
                row(
                    p,
                    kind,
                    a,
                    len(one),
                    *(len(subset(cur[u], kind)) for u in fit.UNITS[1:]),
                    *changes,
                )
            )
    return rows


def tables(rows, signals):
    return [
        "Each task has 384 questions in eight independent scenarios. Flip and Stable count correct pairs out of 192 each, Sets counts all eight linked answers out of 96 sets and All counts all three codes out of 32 groups. Change and its 95% scenario resampling interval compare correct answers with Start. Paired requires the exact same successes under both descriptions.",
        "",
        *table("Panel/Task/Edit/Right/Flip/Stable/Sets/All/Change/Low/High", rows, 3),
        "For the same change to a fact, Relevant measures the average signed change in the internal comparison when the question depends on it. Irrelevant measures the average absolute change when the question asks about the other record. Selective counts pairs where the first is larger than the second, out of 192. Increment isolates the weight change using half the difference between Shared and Reverse. Error checks the maximum discrepancy of their sum from twice Start across the entire panel.",
        "",
        *table("Panel/Task/Signal/Relevant/Irrelevant/Selective/Error", signals, 3),
    ]


def known(cut):
    rows, signals = [], []
    kinds = data.prior.panel.FAMILIES
    for p in trial.previous.WORDS:
        if not trial.previous.marker(p, cut, trial.RESET).exists():
            continue
        scores, _ = measure_known(p, cut)
        qs = data.earlier.questions()[data.earlier.section(p)]
        z = trial.previous.stage(p, cut)
        signals.extend(trace(z, p, data.prior.pairs(qs), kinds))
        rows.extend(per_task(p, scores, kinds, fit.ORDER[:-1]))
    return tables(rows, signals) if rows else []


def measure_known(p, cut):
    z = isolated(earlier.paired)
    z.fit = fit
    z.trial = trial.previous
    return z.generated(p, cut)


def teachers():
    q = data.questions()
    direct = data.reference().checked()["rows"]
    ids = [item.uid for item in trial.deliberation().prompts(trial.slower.EXAM)]

    def score(rows):
        if ids != [r[0] for r in rows]:
            raise ValueError("Teacher matched to wrong graph")
        answers = [
            [x.uid, s.strip() if done else "", n, done, None]
            for x, (_, s, n, done, *_) in zip(q, rows, strict=True)
        ]
        cases = {}
        for p in data.PANELS:
            sl = data.section(p)
            cases[p] = cross.measure(q[sl], answers[sl])[0]
        cases[BOTH] = paired.joint(*cases.values())
        return cases

    out = {"direct": score(direct)}
    if trial.DEST.exists():
        out["long"] = score(trial.deliberation().checked(trial.slower.EXAM)["rows"])
    return out


def overlap(p, scores, refs):
    rows = []
    for budget, targets in refs.items():
        for k, u in product(data.KINDS, ("answer", "both", "all")):
            teacher = subset(targets[p][u], k)
            start = scores[fit.BASE][u] & teacher
            for a, v in scores.items():
                kept = v[u] & teacher
                rows.append(
                    row(
                        p,
                        budget,
                        k,
                        u,
                        a,
                        len(teacher),
                        len(kept),
                        len(teacher - kept),
                        len(kept - start),
                        len(start - kept),
                    )
                )
    return rows


def test(cut, refs):
    results, rows, signals, cost, counts = {}, {}, [], [], []
    for p in data.PANELS:
        if not trial.marker(p, cut, trial.RESET).exists():
            continue
        trial.verify(p, cut)
        z = trial.stage(p, cut)
        qs = data.questions()[data.section(p)]
        signals.extend(trace(z, p, data.pairs(qs), data.KINDS))
        result = {}
        for a in trial.ORDER[:-1]:
            raw, _, sec, rss = z.checked(p, a)
            decoded = earlier.paired.transfer.prev.direct.score.bridge.decode(qs, raw)
            result[a] = cross.measure(qs, decoded)[0]
            ref = z.fit.deployment(a)[1]
            count = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
            cost.append(
                row(
                    p,
                    a,
                    ref["parameters"],
                    ref["bytes"] + z.fit.head(a).stat().st_size,
                    *(f"{x:.2f}" for x in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * sec / count:.2f}",
                )
            )
        results[p] = result
    if not results:
        return []
    if len(results) == 2:
        x, y = (results[p] for p in data.PANELS)
        results[BOTH] = {a: paired.joint(x[a], y[a]) for a in x}
    for p, scores in results.items():
        rows[p] = per_task(p, scores, data.KINDS, trial.ORDER[:-1])
        counts.extend(overlap(p, scores, refs))
    return [
        *tables([item for part in rows.values() for item in part], signals),
        "All controls and rollbacks matched. Gains and losses count teacher successes relative to Start. The direct reference has 24 answer tokens. Long includes a separate reasoning phase with a total allowance of 768 tokens.",
        "",
        *table(
            "Panel/Budget/Task/Unit/Edit/Teacher/Kept/Missed/Gained/Lost", counts, 5
        ),
        "Parameters cover model and adapter. Bytes include the comparison file. Memory in MiB. Milliseconds per traced input include repeats.",
        "",
        *table("Panel/Edit/Parameters/Bytes/KV/Device/Buffers/RSS/ms", cost, 2),
    ]


def report():
    if not data.READY.exists():
        return []
    n = len(data.checked())
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"The earlier route answers were predictable from whether any flight entered the destination. We froze {n:,} new prompts after fixing the edits to the students trimmed in groups of {GROUP} channels. No answers enter generation. Flights and roads ask about the same connections with different wording.",
        "",
        "Simple repeats the two-hop structure. Arrival and Departure close a longer path at the last or first leg. Interior exchanges two middle links, leaving every vertex degree and both endpoint edges unchanged. The primary test is complete Interior sets under both descriptions. Check absolute counts even when the short-budget teacher fails.",
        "",
    ]
    refs = teachers() if data.DEST.exists() else {}
    if refs:
        out.extend(
            table(
                "Budget/Panel/Task/Right/Flip/Stable/Sets/All",
                [
                    row(b, p, k, *(len(subset(x[u], k)) for u in fit.UNITS))
                    for b, answers in refs.items()
                    for p, x in answers.items()
                    for k in data.KINDS
                ],
                3,
            )
        )
    for cut in fit.CUTS:
        old = known(cut)
        fresh = test(cut, refs)
        if old:
            out.extend([f"**Earlier tasks for {cut}**", "", *old])
        if fresh:
            out.extend([f"**Connection test for {cut}**", "", *fresh])
    return out
