"""Evaluate teacher intent against matched label, position and exchange controls."""

import dense_three_contrast_trial as m
import dense_three_inequality_report as earlier
import dense_three_local_rule_report as previous
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can teacher contrasts teach an inequality independently of its wording?**"
ANCHOR = "can-teacher-contrasts-teach-an-inequality-independently-of-its-wording"
f = m.fit
fit = f.fit
score = isolated(earlier)
score.m = m
score.WORDS = (
    "Familiar",
    "Excess or short",
    "Smaller with negation",
    "Larger with negation",
)
audit = isolated(previous.audit)
audit.study, audit.fit = m.sessions, m.model
retention = score.old.first.tools.prior.retention


def milestones():
    yield fit.teacher.REF
    for c in fit.CUTS:
        yield fit.marker(c)
        yield m.trial.stage(c).marker(m.PANEL, fit.LABELS)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in audit.PANELS:
            yield m.sessions.test.marker(c, p)


def novel(qs):
    if len(qs) != 768 or any(
        (q["unit"], q["order"], q["word"], q["side"], q["above"])
        != (i // 32, i // 16 % 2, i // 4 % 4, i // 2 % 2, i % 2)
        for i, q in enumerate(qs)
    ):
        raise ValueError("Unexpected comparison order")
    return {i for i in range(0, len(qs), 4) if qs[i]["word"]}


def comparison(mask, before, after, target):
    before, after, target = (score.groups(s) & mask for s in (before, after, target))
    delta = [
        len(after & unit) - len(before & unit)
        for j in range(0, 768, 32)
        for unit in [set(range(j, j + 32))]
    ]
    return (
        *retention(before, after, target),
        len(after - before),
        len(before - after),
        sum(d > 0 for d in delta),
        delta.count(0),
        sum(d < 0 for d in delta),
        sum(i + 16 in after for i in after if i % 32 < 16),
    )


def answers(c):
    if m.trial.marker(c).exists():
        return m.verify(c), f.ORDER[:-1]
    z = m.trial.stage(c)
    if not z.marker(m.PANEL, fit.LABELS).exists():
        return {}, ()
    f.checked(c)
    arms = f.ORDER[:4]
    raw = {}
    trace = z.checked(m.PANEL, f.BASE)[1]
    for a in arms:
        raw[a], other, *_ = z.checked(m.PANEL, a)
        if trace != other or len(raw[a]) != m.data.N:
            raise ValueError("Changed initial traces")
    for group in zip(*raw.values(), strict=True):
        seen = {}
        for reply in group:
            if seen.setdefault(reply[0][0], reply) != reply:
                raise ValueError("Changed continuation")
    return raw, arms


def report():
    if not fit.teacher.REF.exists():
        return []
    qs = m.data.exam()
    mask = novel(qs)
    teacher = fit.teacher.checked(False)
    direct = score.hits(qs, [(txt, done) for _, txt, _, done in teacher])
    ref = direct[1]
    rows, totals = score.summaries("120B", "direct", direct, ref, ref)
    changes = [row("120B", "direct", "self", *comparison(mask, ref, ref, ref))]
    individual, costs, calibration, follow, interim = [], [], [], [], []
    for c in fit.CUTS:
        if not fit.marker(c).exists():
            continue
        doc = fit.checked(c)
        calibration.extend(
            [
                f"**{c}**. Calibration only. Of 768 histories, the student located the cutoff on {doc['positions'][0]} and the previous readout identified the correct direction on {doc['positions'][3]}. Of 384 pairs, {doc['positions'][1]} had the same predicted location. In that subset, {doc['positions'][2]} changed a recorded coordinate by more than 0.000001 when the later observation changed.",
                "",
                *table(
                    "Signal/Coefficients/Target agrees with label/Zero target/Fit agrees with label",
                    [row(a, fit.dimensions(a), *doc["fit"][a]) for a in fit.METHODS],
                    1,
                ),
            ]
        )
        raw, arms = answers(c)
        if not arms:
            continue
        if f.RESET not in raw:
            interim.append(c)
        body = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
        outcomes = {
            a: score.hits(qs, [(txt, ids[-1] == 2) for ids, txt in raw[a]])
            for a in arms
        }
        base = outcomes[f.BASE][1]
        for a, result in outcomes.items():
            first, second = score.summaries(c, a, result, base, ref)
            rows.extend(first)
            totals.extend(second)
            individual.extend(score.breakdown(qs, c, a, result[1], base, ref))
            for b in (f.BASE, fit.LABELS, fit.SWAP):
                if b in outcomes and (b == f.BASE or a in (fit.INTENT, fit.DIRECT)):
                    changes.append(
                        row(c, a, b, *comparison(mask, outcomes[b][1], result[1], ref))
                    )
            _, _, sec, rss = m.trial.stage(c).checked(m.PANEL, a)
            costs.append(
                row(
                    c, a, body + f.head(c, a).stat().st_size, f"{sec:.2f}", f"{rss:.1f}"
                )
            )
        if m.sessions.engine.marker(c).exists():
            follow.extend(
                line.replace("relative to Initial", "relative to Operator")
                for line in audit.tools(c)
            )
        panels = [p for p in audit.PANELS if m.sessions.test.marker(c, p).exists()]
        if panels:
            follow.extend(
                [
                    "Unaided checks relative to Operator.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Both systems receive the evidence and have 24 tokens for a reply. Operator uses the previous 29 coefficients. Intent learns from teacher responses to hypothetical increases and decreases. Difference learns from its reaction to changed observations. Labels uses the true direction. Exchange swaps the intent targets for half the wording pairs. Word uses the intent targets and a single position.",
        "",
        *calibration,
        "The main comparison covers 144 groups across three unseen wording pairs. Each requires the right decision, evidence and termination on all four combinations of direction and measurement. Gained and Lost count changes on teacher successes relative to the named comparator. Won and Dropped count changes on all groups. Up, Equal and Down count subjects by net group change. Both requires both orders for a subject and wording, out of 72.",
        "",
        *table(
            "File/Write/Compared with/Exact/Teacher/Kept/Missed/Gained/Lost/Won/Dropped/Up/Equal/Down/Both",
            changes,
            3,
        ),
    ]
    if interim:
        out.extend(
            [
                "Interim results for "
                + ", ".join(interim)
                + ". The first four files have identical upstream traces and reproduce continuations after the same opening token. Further controls and rollback are pending.",
                "",
            ]
        )
    out.extend(
        [
            "Each wording covers 192 replies in 48 groups. Signs checks the first word. Exact includes the evidence and stop. Four requires success throughout a group. Gains and losses below compare with Operator on teacher successes.",
            "",
            *table(
                "File/Write/Wording/Signs/Exact/Four signs/Four exact/Teacher/Kept/Missed/Gained/Lost",
                rows,
                3,
            ),
            "All four wording pairs per subject and order, then across both orders.",
            "",
            *table("File/Write/Units/Exact/Teacher/Kept/Missed/Gained/Lost", totals, 2),
        ]
    )
    if costs:
        out.extend(
            [
                "Individual replies. Up, Equal and Down count subjects by change in teacher successes kept. Each topic has 12 subjects.",
                "",
                *table(
                    "File/Write/Subset/Total/Exact/Teacher/Kept/Missed/Gained/Lost/Up/Equal/Down",
                    individual,
                    3,
                ),
                "Deployment bytes including the edited head, generation time including repeats and peak host process memory.",
                "",
                *table("File/Write/Bytes/Seconds/RSS MiB", costs, 2),
                *follow,
            ]
        )
    return out
