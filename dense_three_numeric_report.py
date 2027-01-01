"""Report field locations independently of success on generated decisions."""

import dense_three_evidence_trial_report as old
import dense_three_numeric_pairs as pairs
import dense_three_numeric_trial as m
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row
from width_study import read

TITLE = "**Can two small projections recover the supporting evidence?**"
ANCHOR = "can-two-small-projections-recover-the-supporting-evidence"
f = m.fit
fit = f.fit
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    for c in f.f.CUTS:
        yield fit.marker(c)
        yield f.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


def locations(c):
    doc = fit.checked(c)
    return [
        f"**{c}**. Original positions from native generation. First and Reordered cover all histories with the requested card. Verdict includes just those needing an answer. Right sign further limits Verdict to correct opening tokens. Both requires the card ID and the observation. Distractor and Cutoff as value are two specific errors.",
        "",
        *table(
            "Subset/Total/Cutoff/Card ID/Value/Both/Distractor/Cutoff as value",
            [
                row(k, *v)
                for k, v in zip(
                    ("First", "Reordered", "Verdict", "Right sign"),
                    doc[fit.REF],
                    strict=True,
                )
            ],
            1,
        ),
        "Scoring saved activations with new weights. Before and After use only one boundary of each candidate plus subject evidence. Full combines both boundaries with subject evidence. Local excludes the subject scores. Wrong uses the other card and the cutoff as its targets. Each row has 192 histories. The last three columns require the stated locations on both layouts of the same history.",
        "",
        *table(
            "Fit/Order/Card/Value/Both/Distractor/Cutoff as value/Moved card/Moved value/Moved both/Moved distractor/Moved cutoff as value/Card twice/Value twice/Both twice",
            [
                row(a, label, *v)
                for a in fit.ARMS
                for label, v in zip(
                    ("First", "Reordered"), doc["scores"][a], strict=True
                )
            ],
            2,
        ),
    ]


def sizes(c):
    f.checked(c)
    base = f.head(c, f.BASE).stat().st_size
    body = read(f.f.prior.old.time.cap.export.READY)["data"]["files"][c]["bytes"]
    rows = []
    for a in f.ORDER[:-1]:
        n = f.head(c, a).stat().st_size
        rows.append(row(a, 2 * f.f.d.D - (base - n) // 4, n, body + n, base - n))
    return [
        "The first numeric column counts coefficients for the two locators. Bytes include the served head and model, excluding the runtime. Fixed retains both earlier locators and keeps the prompt locations unchanged during generation. Card and Value replace only the named row. All edits retain the same conditional removal of the two competing residual contributions.",
        "",
        *table("Write/Coefficients/Head bytes/Total bytes/Bytes saved", rows, 1),
    ]


def report():
    cuts = [c for c in f.f.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
    ]
    for c in cuts:
        out.extend(locations(c))
        if f.marker(c).exists():
            out.extend(sizes(c))
        if m.trial.marker(c).exists():
            body = paired.replies(c)
            body[0] = (
                "The original and rollback reproduced every earlier Both-off reply and comparison signal. Changing only card locations or fixing the original addresses left initial tokens unchanged. The full edit reproduced the first token of Value. Each order covers 384 histories. Gains and losses compare with Both-off on teacher successes."
            )
            out.extend(body)
            out.extend(pairs.thresholds(c))
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Both-off")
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
                    "Unaided checks relative to Both-off.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
