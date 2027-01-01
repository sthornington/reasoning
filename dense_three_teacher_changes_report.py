"""Compare teacher levels and within-question differences on common controls."""

import dense_three_order_report as earlier
import dense_three_teacher_changes as stage
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does transferring a change in confidence preserve more decisions?**"
ANCHOR = "does-transferring-a-change-in-confidence-preserve-more-decisions"
fit, first = stage.fit, earlier.first
audit = isolated(first.tools)
audit.study, audit.fit = fit.sessions, fit.model


def milestones():
    for c in fit.f.cap.CUTS:
        yield fit.marker(c)
        yield stage.trial.marker(c)
        yield fit.sessions.engine.marker(c)
        for p in first.tools.PANELS:
            yield fit.sessions.test.marker(c, p)


def combined(old, new):
    if old[stage.BASE] != new[stage.BASE] or set(old) & set(new) != {stage.BASE}:
        raise ValueError("Different controls or duplicate treatment")
    for a in (stage.BASE, *stage.old.EDITS, *stage.EDITS):
        v = new[a] if a in new else old[a]
        yield row(a, v[0], v[1], v[2], v[5], v[9], v[10], v[11], v[15], v[16], v[17])


def paired_replies(c, qs, targets):
    old, new = stage.old.trial, stage.trial
    old.verify(c)
    new.verify(c)
    left, right = old.stage(c), new.stage(c)
    if (
        left.checked(old.PANEL, stage.BASE)[:2]
        != right.checked(new.PANEL, stage.BASE)[:2]
    ):
        raise ValueError("Different paired controls")
    rows = []
    for index, label in enumerate(("Initial", "Reordered")):
        hits = {}
        for a in (*stage.old.EDITS, *stage.EDITS):
            z = left if a in stage.old.EDITS else right
            raw = z.checked(new.PANEL, a)[0][384 * index : 384 * (index + 1)]
            _, hits[a] = first.outcomes(
                qs[index], [(text, tok[-1] == 2) for tok, text in raw]
            )
        for a in (stage.old.HARD, stage.old.SOFT, stage.REVERSE):
            for b in (stage.CENTER, stage.SCALE):
                before, after = hits[a], hits[b]
                rows.append(
                    row(
                        label,
                        a,
                        b,
                        len(before),
                        len(after - before),
                        len(before - after),
                        *first.tools.prior.retention(before, after, targets[index][1]),
                    )
                )
    return [
        "Paired changes on the same replies. Added and Dropped count every exact reply gained and lost against the named reference. Gained and Lost restrict those changes to teacher successes.",
        "",
        *table(
            "Order/Reference/Write/Before/Added/Dropped/Right/Teacher/Kept/Missed/Gained/Lost",
            rows,
            3,
        ),
    ]


def report():
    cuts = [c for c in fit.f.cap.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "The same three rows receive different training signals. Labels uses exact actions. Teacher uses softened scores. Displaced swaps the teacher scores between opposite card conditions. Center replaces each group’s average with the training action frequencies. Scaled also matches the variation of the exact labels. Opposite reverses that variation. All three new treatments use the same average. These edits add no parameters and save no bytes.",
        "",
    ]
    for c in cuts:
        old, new = stage.old.checked(c)["held"], fit.checked(c)["held"]
        out.extend(
            [
                f"**{c}**. Opening diagnostics on the initial order. Open and Next are earlier controls out of 384 and 372. Earthquake and Rainfall each have 120 openings. On oxygen and solar, Rank counts the required action winning among all 23 actions. Pass also requires both thresholds. Each is out of 192. Change requires both endpoints passing with the correct action on 144 changed pairs per topic. Complete generation and independent search are separate tests.",
                "",
                *table(
                    "Write/Open/Next/Earthquake/Rainfall/Oxygen rank/Pass/Change/Solar rank/Pass/Change",
                    list(combined(old, new)),
                    1,
                ),
                "Relative scores among three actions only. Move counts shifts toward the required action, Larger also beats the unrelated digit change and Both requires correct choices at both endpoints. Each is out of 144. Conditional compares the date effect with and without the requested card over 48 pairs.",
                "",
                *table(
                    "Topic/Observation/Write/Move/Larger/Both/Conditional",
                    list(earlier.contrasts(c, stage.s)),
                    3,
                ),
            ]
        )
        if stage.trial.marker(c).exists():
            questions, targets, _ = earlier.teacher()
            out.extend(
                earlier.replies(
                    c,
                    questions,
                    targets,
                    stage.s,
                    description="Center, Scaled and Opposite use the changes in the teacher’s scores described above.",
                )
            )
            if stage.old.trial.marker(c).exists():
                out.extend(paired_replies(c, questions, targets))
        if fit.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Original")
                for line in audit.tools(c)
            )
        panels = [
            p for p in first.tools.PANELS if fit.sessions.test.marker(c, p).exists()
        ]
        if panels:
            out.extend(
                [
                    "Independent unaided reasoning checks with restoration.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [v for p in panels for v in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
