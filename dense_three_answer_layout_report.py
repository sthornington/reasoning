"""Compare the corrected schedule with a deployable three-row repair."""

import dense_three_answer_layout as study
import dense_three_answer_steps_report as prior
import dense_three_command_fit_report as tools
from dense_action_parent import isolated
from dense_channel_report import table

TITLE = "**Can three rows repair the command layout?**"
ANCHOR = "can-three-rows-repair-the-command-layout"
audit = isolated(tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.old.cap.CUTS:
        yield study.correct.marker(c)
        yield study.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield study.sessions.test.marker(c, p)


def schedule(c):
    study.checked(c)
    old = study.prior.checked(c)
    fixed = study.correct.checked(c)
    for a in study.prior.ORDER:
        first, second = old[a], fixed[a]
        if first[0] != second[0] or any(
            x[0] != y[0] for x, y in zip(first[2], second[2], strict=True)
        ):
            raise ValueError("A separator correction changed the opening")
        if (
            a in (study.prior.BASE, study.prior.OPEN, study.prior.RESET)
            and first[1] != second[1]
        ):
            raise ValueError("Unchanged schedule drifted")
    return prior.results(c, fixed)[1]


def report():
    cuts = [c for c in study.old.cap.CUTS if study.correct.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Corrected operation sequence with the original weights. Only the two separator positions change. Both uses the detector and the corrected sequence. Negate also reverses the comparison. All inputs and first decisions matched the previous schedule. These are assisted replies using the groups and measures above. They earn no tool credit.",
        "",
        *table(
            "File/Intervention/Group/N/Verdict/Right/Card/Magnitude/Pair/Parsed/Correct",
            [x for c in cuts for x in schedule(c)],
            3,
        ),
    ]
    for c in cuts:
        out.extend(
            [
                f"**{c}**. The independent sessions below start from the original questions. Legacy uses the original command edit. Mode3 restores the older decoder vocabulary. Merged pools the three separator rows and clears the two obsolete positions. Names restores the earlier multi-token name projections at those positions while keeping the pooled space row. The file size stays fixed.",
                "",
            ]
        )
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Legacy")
                for line in audit.tools(c)
            )
        else:
            out.extend(["Independent sessions and restoration pending.", ""])
        panels = [p for p in tools.PANELS if study.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Independent reasoning controls for the Names edit with rollback. Replication tests the single-record questions.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [line for p in panels for line in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
