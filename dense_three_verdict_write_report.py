"""Report gated causal effects independently of incomplete verdicts."""

import dense_three_evidence_trial_report as old
import dense_three_verdict_report as trace
import dense_three_verdict_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Which internal write overrides a correct verdict?**"
ANCHOR = "which-internal-write-overrides-a-correct-verdict"
f = m.fit
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    for c in f.f.CUTS:
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


def score(qs, teacher, variants):
    counts = []
    for label, subset in (("All", set(range(len(qs)))), ("Teacher", teacher)):
        targets = {
            i: trace.YES if q["gold"].startswith("YES ") else trace.NO
            for i, q in enumerate(qs)
            if i in subset and q["gold"].startswith(("YES ", "NO "))
        }
        initial = None
        for a, records in variants.items():
            if len(records) != len(qs):
                raise ValueError("Unpaired records")
            right = {i for i, t in targets.items() if records[i][0][0] == t}
            letter = {i for i in targets if records[i][0][0] in trace.LETTER}
            exact = {
                i
                for i in targets
                if records[i][1].strip() == qs[i]["gold"] and records[i][0][-1] == 2
            }
            if initial is None:
                if a != f.BASE:
                    raise ValueError("Missing reference")
                initial = right, exact
            first, complete = initial
            counts.append(
                row(
                    label,
                    a,
                    len(targets),
                    len(letter),
                    len(right),
                    len(right - first),
                    len(first - right),
                    len(exact),
                    len(exact - complete),
                    len(complete - exact),
                )
            )
    return counts


def by_sign(qs, teacher, variants):
    rows = []
    for label, subset in (("All", range(len(qs))), ("Teacher", teacher)):
        for word, token in (("YES", trace.YES), ("NO", trace.NO)):
            cases = [i for i in subset if qs[i]["gold"].startswith(word + " ")]
            for a, records in variants.items():
                yes = no = exact = 0
                for i in cases:
                    ids, text = records[i]
                    yes += ids[0] == trace.YES
                    no += ids[0] == trace.NO
                    exact += ids[-1] == 2 and text.strip() == qs[i]["gold"]
                right = yes if token == trace.YES else no
                rows.append(
                    row(
                        label,
                        word,
                        a,
                        len(cases),
                        yes,
                        no,
                        len(cases) - yes - no,
                        right,
                        exact,
                    )
                )
    return rows


def verdicts(c, arms):
    questions, targets, _ = old.prior.teacher()
    teacher = {j + 384 * i for i, v in enumerate(targets) for j in v[1]}
    z = m.trial.stage(c)
    qs = questions[0] + questions[1]
    variants = {a: z.checked(m.PANEL, a)[0] for a in arms}
    return score(qs, teacher, variants), by_sign(qs, teacher, variants)


def report():
    cuts = [c for c in f.f.CUTS if m.trial.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Joint is the unmodified locator. Letters-off removes the A/B contribution. Compare-off removes the comparison write, holding the original scale of the A/B contribution fixed. Both-off removes both. Flip negates the A/B contribution. Force bypasses vocabulary arbitration for the model’s own verdict. The latter is a diagnostic. Each file keeps the original parameter count and byte size.",
        "",
    ]
    for c in cuts:
        body = paired.replies(c)
        counts, signs = verdicts(c, f.ORDER[:-1])
        body[0] = (
            "Each order contains 384 histories. Joint matched the original student. All comparison signals, replies outside the model’s verdict gate and continuations after identical opening tokens matched. Force reproduced the model’s proposals at gated verdicts. Rollback restored every reply. Gains and losses compare with Joint on the same teacher successes."
        )
        out.extend(
            [
                f"**{c}**. Letters counts actual A or B openings. Signs counts correct first verdict tokens. Exact also requires the evidence and stop. Gains and losses compare each outcome with Joint. Teacher limits the panel to correct teacher replies.",
                "",
                *table(
                    "Subset/Write/Total/Letters/Signs/Gained/Lost/Exact/Gained/Lost",
                    counts,
                    2,
                ),
                "Split by the required answer to detect a shift toward a single response. Other includes every opening outside YES and NO. Right checks only the first token.",
                "",
                *table(
                    "Subset/Required/Write/Total/YES/NO/Other/Right/Exact", signs, 3
                ),
                *body,
            ]
        )
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Joint")
                for line in audit.tools(c)
            )
        panels = [
            p
            for p in old.prior.first.tools.PANELS
            if m.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Unaided checks relative to Joint.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
