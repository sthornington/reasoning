"""Separate source choice, command continuation and successful sessions."""

from collections import Counter

import dense_three_command_fit_report as tools
import dense_three_request as study
import dense_three_request_probe as p
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

TITLE = "**Is the first failure choosing the source or finishing the request?**"
ANCHOR = "is-the-first-failure-choosing-the-source-or-finishing-the-request"
audit = isolated(tools)
audit.study, audit.fit = study.sessions, study.model


def milestones():
    for c in study.f.cap.CUTS:
        yield p.marker(c)
        yield study.marker(c)
        yield study.sessions.engine.marker(c)
        for panel in tools.PANELS:
            yield study.sessions.test.marker(c, panel)


def exact(item, command):
    return item[0][-1] == 2 and item[1].split() == command.split()


def score(labels, items):
    groups = {}
    for i, (k, need, name, date) in enumerate(labels):
        if need == "read":
            continue
        web = need == "web"
        goal = "WEB " + date if web else "FACT " + name
        counts = groups.setdefault((k, "web" if web else "facts"), Counter())
        counts["n"] += 1
        first = items[p.BASE][i]
        counts["source"] += int(first[0][0] == (p.WEB_TOKEN if web else p.FACT_TOKEN))
        counts["natural"] += int(exact(first, goal))
        counts["given"] += int(exact(items[p.WEB if web else p.FACT][i], goal))
        hits = []
        for a in (p.DATE,) if web else (p.ONE, p.TWO, p.THREE):
            hit = exact(items[a][i], goal)
            counts[a] += int(hit)
            hits.append(hit)
        counts["any"] += int(any(hits))
    return groups


def probe(c):
    data = p.checked(c)
    scores = score(p.cases(c)[1], {a: v[1] for a, v in data.items()})
    return [
        row(
            c,
            k,
            kind,
            *(
                v[j]
                for j in (
                    "n",
                    "source",
                    "natural",
                    "given",
                    p.ONE,
                    p.TWO,
                    p.THREE,
                    p.DATE,
                    "any",
                )
            ),
        )
        for (k, kind), v in scores.items()
    ]


def report():
    cuts = [c for c in study.f.cap.CUTS if p.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Independent first turns from the Direction model and assisted controls. Source counts a correct first token, Natural a correct complete request with stop. Given fixes the first operation to the correct source. One, Two and Three supply a full sequence for each possible name length. Date supplies the operations for a month request. The model still selects every argument. Any counts cases solved at some supplied length or by the date sequence. The length selection uses the answer after generation and gives no task credit. The complete natural first turns matched the previous sessions and repeated after rollback.",
        "",
        *table(
            "File/Panel/Need/N/Source/Natural/Given/One/Two/Three/Date/Any",
            [x for c in cuts for x in probe(c)],
            3,
        ),
    ]
    for c in cuts:
        if not study.marker(c).exists():
            continue
        info = study.checked(c)
        out.extend(
            [
                f"**{c}**. Source changes three opening rows. Fields changes twenty continuation rows. Joint does both. Paired adds matched differences to the opening fit. Exchange swaps the two source rows after the joint edit. Detector, comparison, copy locations and deployment size are fixed.",
                "",
                "Held synthetic positions with correct preceding tokens. Open counts 384 earlier openings and Next counts 372 earlier continuations. Earthquake and Rain each count 120 new openings on 12 held subjects. Change requires the correct action on both sides of 60 pairs where the source or decision should change. Same requires two correct choices on 36 pairs that preserve the action. These pairs overlap.",
                "",
                *table(
                    "Edit/Open/Next/Earthquake/Change/Same/Rain/Change/Same",
                    [row(a, *info["held"][a]) for a in study.ORDER[:-1]],
                    1,
                ),
            ]
        )
        if study.sessions.engine.marker(c).exists():
            out.extend(
                line.replace("relative to Initial", "relative to Direction")
                for line in audit.tools(c)
            )
        panels = [
            panel
            for panel in tools.PANELS
            if study.sessions.test.marker(c, panel).exists()
        ]
        if panels:
            out.extend(
                [
                    "Independent reasoning checks on the same physical file. Both opening fits preserve the comparison trace, and rollback repeated all original replies.",
                    "",
                    *table(
                        "Panel/Unit/Write/Right/Teacher/Kept/Missed/Gained/Lost",
                        [line for panel in panels for line in audit.guard(c, panel)],
                        3,
                    ),
                ]
            )
    return out
