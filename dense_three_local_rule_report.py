"""Measure the compression and transfer of the inequality direction."""

import dense_three_evidence_trial_report as old
import dense_three_local_rule_trial as m
import dense_three_numeric_pairs as pairs
import dense_three_verdict_write_report as verdict
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does local activation carry the direction of the comparison?**"
ANCHOR = "does-local-activation-carry-the-direction-of-the-comparison"
f = m.fit
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    for c in f.f.CUTS:
        yield f.fit.marker(c)
        yield f.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


def diagnostic(c):
    doc = f.fit.checked(c)
    out = [
        f"**{c}**. Cross-tabulation for Full, the student with both numeric locators. A direction is correct if the sign of the old comparison projection matches the requested inequality. The verdict column tests the generated first token. Counts cover 192 decisions. The zero column also counts any zero direction on emitted verdicts.",
        "",
        *table(
            "Direction and verdict right/Direction only/Verdict only/Both wrong/No verdict/Zero",
            [row(*doc["original"])],
            0,
        ),
        "Read the requested direction from recorded activations at the labeled cutoff. Operator is two positions before the cutoff digit, Space one position before it, and Digit on it. Each evaluation column has 192 histories with the requested card. The same questions appear with the ID moved. These results test recognition of two phrases and use labeled positions only for diagnosis.",
        "",
        *table(
            "Read/Training of 768/First/Reordered/Moved first/Moved reordered",
            [row(a, *doc["readers"][a]) for a in f.fit.OFFSETS],
            1,
        ),
    ]
    if f.marker(c).exists():
        f.checked(c)
        base = f.head(c, f.BASE).stat().st_size
        out.extend(
            [
                "At runtime the model locates the cutoff. Shift reads the operator projection one position later. Negate reverses that projection. Sizes cover the stored head. The remaining model is unchanged.",
                "",
                *table(
                    "Write/Coefficients/Head bytes/Bytes saved",
                    [
                        row(
                            a,
                            f.D if a == f.BASE else 29,
                            f.head(c, a).stat().st_size,
                            base - f.head(c, a).stat().st_size,
                        )
                        for a in f.ORDER[:-1]
                    ],
                    1,
                ),
            ]
        )
    return out


def replies(c):
    body = paired.replies(c)
    body[0] = (
        "Full repeated the earlier two-locator deployment. Comparison signals, replies outside the predicted gate, continuations after identical opening tokens and rollback agreed. Gains and losses compare with Full on teacher successes."
    )
    qs, target = pairs.teacher()
    z = m.trial.stage(c)
    raw = {a: z.checked(m.PANEL, a)[0] for a in f.ORDER[:-1]}
    return [
        "On 96 pairs only the threshold changes across the same observation. Signs requires both correct opening verdicts. Exact and Teacher require both complete replies. Gains and losses count changes on successful teacher pairs relative to Full.",
        "",
        *table(
            "Write/Signs/Exact/Teacher/Kept/Missed/Gained/Lost",
            pairs.changes(qs, raw, target, f.BASE),
            1,
        ),
        "Split each study by required sign. Right counts the correct first token. The Teacher subset includes only histories that the teacher completed correctly.",
        "",
        *table(
            "Subset/Required/Write/Total/YES/NO/Other/Right/Exact",
            verdict.by_sign(qs, target, raw),
            3,
        ),
        *body,
    ]


def report():
    cuts = [c for c in f.f.CUTS if f.fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
    ]
    for c in cuts:
        out.extend(diagnostic(c))
        if m.trial.marker(c).exists():
            out.extend(replies(c))
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Full")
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
                    "Unaided checks relative to Full.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
