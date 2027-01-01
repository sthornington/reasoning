"""Distinguish diagnostic removal of mean offsets from deployed sign changes."""

import dense_three_evidence_means as m
import dense_three_evidence_trial_report as old
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can the evidence rows ignore a question’s starting score?**"
ANCHOR = "can-the-evidence-rows-ignore-a-questions-starting-score"
paired = isolated(old)
paired.study = m.study
audit = isolated(old.prior.first.tools)
audit.study, audit.fit = m.sessions, m.model


def milestones():
    for c in m.a.CUTS:
        yield m.marker(c)
        yield m.trial.marker(c)
        yield m.sessions.engine.marker(c)
        for p in old.prior.first.tools.PANELS:
            yield m.sessions.test.marker(c, p)


def totals(doc):
    out = []
    acts = []
    for a in m.ORDER[:-1]:
        v = doc["rows"][a]
        for k, r in enumerate(v["axes"]):
            out.append(row(a, m.a.FACTORS[k], *r[:4], *(f"{x:.4f}" for x in r[4:])))
        for name, score in zip(("Initial", "Reordered"), v["results"], strict=True):
            acts.append(row(a, name, *score[:7]))
    return out, acts


def report():
    cuts = [c for c in m.a.CUTS if m.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Labels uses the original individual fits at blocks 11 and 13. Differences learns only from deviations within each training question. Project also removes the 191 directions spanned by the centered training means. Shuffled removes the same number of directions after regrouping the training examples. Teacher uses the same projection as Project and weights the targets by the teacher’s shifts. All deployed versions have the same number of coefficients, read one history at a time and use identical continuation weights.",
        "",
    ]
    for c in cuts:
        rows, acts = totals(m.checked(c))
        out.extend(
            [
                f"**{c}**. Right is out of 768 individual signs. Move and Both count correctly ordered changes and pairs with both signs correct out of 384. Centered is an unavailable diagnostic using all eight versions of a test question. Offset is the median absolute group average, Signal the median half difference in the relevant factor and Digit the median absolute shift from the irrelevant digit. Compare scores within each fit because scale can change.",
                "",
                *table(
                    "Fit/Factor/Right/Move/Both/Centered/Offset/Signal/Digit", rows, 2
                ),
                "Action type predicted by the two stored rows on a single prompt. This omits the detector and vocabulary competition. Each order contains 384 histories, 288 changed pairs, 288 stable pairs and 48 groups.",
                "",
                *table(
                    "Fit/Order/Catalog/Date/Answer/Right/Change/Stable/Groups", acts, 2
                ),
            ]
        )
        if m.trial.marker(c).exists():
            out.extend(
                line.replace("relative to Omit", "relative to Labels").replace(
                    "The initial omission baseline repeated",
                    "The earlier two-row baseline repeated on both orders",
                )
                for line in paired.replies(c)
            )
        if m.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Labels")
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
                    "Unaided checks relative to Labels.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [r for p in panels for r in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
