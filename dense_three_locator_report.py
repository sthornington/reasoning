"""Check whether evidence locations generalize and improve independent decisions."""

import dense_three_command_fit_report as tools
import dense_three_direction_report as direction
import dense_three_locator as study
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Can three location projections disentangle the two numbers?**"
ANCHOR = "can-three-location-projections-disentangle-the-two-numbers"
audit = isolated(tools)
audit.study, audit.fit = study.sessions, study.model
assisted = isolated(direction)
assisted.study = study.probe


def milestones():
    for c in study.f.cap.CUTS:
        yield study.marker(c)
        yield study.probe.assisted(c)
        yield study.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield study.sessions.test.marker(c, p)


def report():
    cuts = [c for c in study.f.cap.CUTS if study.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Direction starts from the one-row rule repair. Card replaces only the card location. Values replaces the two projections addressing the comparison inputs. Joint applies all three. Exchange switches the two numeric projections after applying all three. The same detector, command logic and comparison weights are used throughout.",
        "",
    ]
    for c in cuts:
        held = study.checked(c)["held"]
        out.extend(
            [
                f"**{c}**. Exact locations on 24 held synthetic histories. Each projection was fit using all token positions of 96 training histories.",
                "",
                *table(
                    "Edit/Card/Threshold/Measurement/All three",
                    [row(a, *held[a]) for a in study.ORDER[:-1]],
                    1,
                ),
            ]
        )
        if study.probe.assisted(c).exists():
            out.extend(
                [
                    "All evidence and operation timing are supplied. Limit and Value count matching input content. Same counts a shared location for both. Located requires both matches. Unequal restricts Located to different values. Right and Aligned use that subset. Verdict counts correct first tokens across the entire group. Pair counts both correct numbers in the reply. The first rule signal stayed fixed and swapping numeric projections exchanged the two selected positions. All original traces repeated after restoration.",
                    "",
                    *table(
                        "Edit/Group/N/Rule/Limit/Value/Same/Located/Equal/Unequal/Right/Aligned/Verdict/Pair/Parsed/Complete",
                        assisted.results(c),
                        2,
                    ),
                ]
            )
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Direction")
                for line in audit.tools(c)
            )
        panels = [p for p in tools.PANELS if study.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Independent reasoning controls for the joint pointer edit. Baseline and rollback reproduced the original responses.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [line for p in panels for line in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
