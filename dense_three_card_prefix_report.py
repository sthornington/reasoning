"""Quantify whether generation diverts a card pointer into the unfinished reply."""

from collections import Counter

import dense_three_answer_steps_report as prior
import dense_three_card_prefix as study
import dense_three_command_fit_report as tools
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Does the student copy from its own unfinished answer?**"
ANCHOR = "does-the-student-copy-from-its-own-unfinished-answer"
audit = isolated(tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.f.cap.CUTS:
        yield study.marker(c)
        yield study.probe.assisted(c)
        yield study.sessions.engine.marker(c)
        for p in tools.PANELS:
            yield study.sessions.test.marker(c, p)


def classify(gold, seq, reply, trace):
    v = prior.measure(gold, seq, reply, trace)
    # Index three asks for the second digit after verdict, space and first digit.
    new = len(trace) >= 4 and trace[3][7] == len(seq) + 2
    stopped = new and len(trace) == 4 and trace[3][0] == 2 and reply[0][-1] == 2
    v["new"] = int(new)
    v["stopped"] = int(stopped)
    v["lost"] = int(v["magkey"] and not v["mag"])
    v["explained"] = int(stopped and v["lost"])
    return v


def results(c):
    data = study.probe_check(c)
    _, gold, _ = study.diag.cases(c)
    rows = []
    for a in study.ORDER[:-1]:
        ids, replies, traces = data[a][:3]
        counts = Counter()
        for q, x, reply, trace in zip(gold, ids, replies, traces, strict=True):
            counts.update(classify(q, x, reply, trace))
        rows.append(
            row(
                a,
                *(
                    counts[k]
                    for k in (
                        "n",
                        "cardkey",
                        "new",
                        "stopped",
                        "lost",
                        "explained",
                        "card",
                        "mag",
                        "pair",
                        "valid",
                        "all",
                    )
                ),
            )
        )
    return rows


def report():
    cuts = [c for c in study.f.cap.CUTS if study.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Joint starts from the three location projections. Short trains the card projection with the synthetic verdict and one space appended. Duplicate includes the space state twice. Prefix includes the state after the first card digit instead. All other model bytes remain fixed.",
        "",
    ]
    for c in cuts:
        info = study.checked(c)
        out.extend(
            [
                f"**{c}**. Correct input locations on 24 held synthetic cases with the original prompt, after two supplied tokens and after three. The deployment evaluates its own replies.",
                "",
                *table(
                    "Edit/Prompt/After space/After digit",
                    [row(a, *info["held"][a]) for a in study.ORDER[:-1]],
                    1,
                ),
            ]
        )
        if study.probe.assisted(c).exists():
            out.extend(
                [
                    "Assisted replies use the corrected operation sequence. Initial counts a correct card address at the first step. Self counts choosing the just-generated first digit as the start of the card while requesting the next digit. Stop counts these choices that ended immediately. Lost counts replies that initially located the right magnitude but failed to emit it. Explained counts Lost cases with this specific stop. Card, Magnitude and Pair require exact output positions. Parsed and Complete use the ordinary parser. Verdict tokens, numbers used in the comparison and the rule signal are unchanged at the first step. Restoration reproduced all earlier replies.",
                    "",
                    *table(
                        "Edit/N/Initial/Self/Stop/Lost/Explained/Card/Magnitude/Pair/Parsed/Complete",
                        results(c),
                        1,
                    ),
                ]
            )
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Joint")
                for line in audit.tools(c)
            )
        panels = [p for p in tools.PANELS if study.sessions.test.marker(c, p).exists()]
        if panels:
            out.extend(
                [
                    "Independent controls before and after learning the prefix and after rollback.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [line for p in panels for line in audit.guard(c, p)],
                        3,
                    ),
                ]
            )
    return out
