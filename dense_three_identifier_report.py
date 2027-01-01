"""Attribute identifier errors to pointer selection or failed copying."""

from collections import Counter

import dense_three_identifier as probe
import dense_three_identifier_wind as wind
from dense_channel_report import table
from followups import row

TITLE = "**Does the compact student select the wrong identifier or fail to write it?**"


def milestones():
    for panel in probe.PANELS:
        yield probe.marker(panel)


def fields(case, record):
    (tokens, text), _ = record
    kind, value = probe.study.previous.route.br.steps.service.g.e.task.action(
        text, tokens[-1] == 2
    )
    if kind != "answer":
        return {}
    verdict, card, number = value.split()
    correct = (
        verdict == case.verdict and card == case.card and float(number) == case.value
    )
    return {
        "parsed": 1,
        "verdict": int(verdict == case.verdict),
        "card": int(card == case.card),
        "number": int(float(number) == case.value),
        "correct": int(correct),
    }


def copied(case, record):
    (tokens, _), steps = record
    if (
        len(tokens) < 6
        or [s[1] for s in steps[2:5]] != [15, 16, 17]
        or not all(s[2] for s in steps[2:5])
    ):
        return {}
    positions = [s[0] for s in steps[2:5]]
    context = tuple(case.prompt) + tokens
    if len(set(positions)) != 1 or positions[0] + 2 >= len(case.prompt):
        return {"active": 1}
    index = positions[0]
    return {
        "active": 1,
        "stable": 1,
        "requested": int(index == case.correct),
        "followed": int(tokens[2:5] == context[index : index + 3]),
    }


def summary(panel):
    states = (wind.stage() if panel == probe.WIND else probe).checked(panel)
    pointer = []
    rows = []
    for group in dict.fromkeys(case.group for case, _ in states):
        cases = [(case, replies) for case, replies in states if case.group == group]
        initial = 0
        writes = Counter()
        for case, replies in cases:
            natural = replies[probe.NATURAL]
            initial += natural[1][0][0] == case.correct
            if fields(case, natural):
                writes.update(copied(case, natural))
        pointer.append(
            row(
                group,
                len(cases),
                initial,
                *(writes[k] for k in ("active", "stable", "requested", "followed")),
            )
        )
        for arm in probe.ORDER[:-1]:
            stats = Counter()
            hits = set()
            for i, (case, replies) in enumerate(cases):
                outcomes = fields(case, replies[arm])
                stats.update(outcomes)
                if outcomes.get("correct"):
                    hits.add(i)
            if arm == probe.NATURAL:
                baseline = hits
            rows.append(
                row(
                    group,
                    arm,
                    *(
                        stats[k]
                        for k in ("parsed", "verdict", "card", "number", "correct")
                    ),
                    len(hits - baseline),
                    len(baseline - hits),
                )
            )
    return [
        "The natural selector at the opening is correct in Initial. Among parsed replies, Active counts all three digit coordinates firing at positions two to four. Stable requires selecting one position in the prompt for all three digits. Requested and Followed count stable selections targeting the requested card and writing the selected digits respectively.",
        "",
        *table("Panel/Count/Initial/Active/Stable/Requested/Followed", pointer, 1),
        "Parsed requires a terminated answer of the expected form. The next three columns count correct fields among parsed answers. All requires all three fields. Gains and losses compare complete answers with natural selection. Removing the intervention restored every response and pointer trace.",
        "",
        *table(
            "Panel/Pointer/Parsed/Verdict/Card/Measurement/All/Gained/Lost", rows, 2
        ),
    ]


def report():
    ready = [p for p in probe.PANELS if probe.marker(p).exists()]
    if not ready:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-the-compact-student-select-the-wrong-identifier-or-fail-to-write-it). These interventions supply the position of the requested or a distractor record to the selector for three digits. They measure possible recovery with privileged information. Search is restricted to the first answer opportunity on 45 successful request sequences. Reading contains all 48 controls. Wind uses 192 separate verdict requests.",
        "",
        '<a id="does-the-compact-student-select-the-wrong-identifier-or-fail-to-write-it"></a>',
        "",
        *(line for panel in ready for line in summary(panel)),
    ]
