"""Separate failures in the command sequence from failures locating the date."""

from ctypes import c_float
from statistics import median

import dense_three_weather_replay as r
from dense_channel_report import table
from followups import row

TITLE = "**Why does the student restart a date request when the subject changes?**"
ANCHOR = "why-does-the-student-restart-a-date-request-when-the-subject-changes"


def milestones():
    yield r.READY


def stage(trace, exclude=False):
    winner = max(
        (j for j in range(23) if not (exclude and j == 1)), key=trace.__getitem__
    )
    if trace[24] < c_float(0.7).value or trace[winner] < c_float(0.35).value:
        return -1
    return winner


def scores(blocks, choices, examples):
    scores = []
    trace = []
    for domain, offset in (("Quakes", 0), ("Rain", 480)):
        ids = [k for k, (i, *_) in enumerate(examples) if offset <= i < offset + 480]
        first = [choices[k] for k in ids]
        trace.append(
            row(
                domain,
                sum(stage(x) == 1 for x in first),
                sum(stage(x) == 5 for x in first),
                sum(stage(x) < 0 for x in first),
                sum(stage(x, True) == 5 for x in first),
                f"{median(x[1] - x[5] for x in first):.3f}",
            )
        )
        correct = {}
        for arm in r.ORDER[:-1]:
            pairs = {k: (blocks[arm][k][0], examples[k][-1]) for k in ids}
            correct[arm] = {k for k, (a, b) in pairs.items() if a == b}
            ref = correct[r.FREE] if arm in (r.FREE, r.WEB) else correct[r.WEB]
            scores.append(
                row(
                    domain,
                    arm,
                    sum(a[:2] == b[:2] for a, b in pairs.values()),
                    sum(a[:3] == b[:3] for a, b in pairs.values()),
                    len(correct[arm]),
                    len(correct[arm] - ref),
                    len(ref - correct[arm]),
                )
            )
    return trace, scores


def report():
    if not r.READY.exists():
        return []
    trace, rows = scores(*r.checked(), r.cases())
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Only the 144 histories per topic requiring a date. The same date projection was used throughout. After supplying WEB, Restart counts a second WEB decision, Next counts the correct second role, and Off counts a bypassed writer. Excluding WEB measures how often the next eligible role would then be correct. Margin is the median restart score minus the next role score.",
        "",
        *table("Topic/Restart/Next/Off/Excluding WEB/Margin", trace, 1),
        "Free is ordinary generation. Source supplies WEB. The remaining diagnostics also supply WEB. Second supplies only the next role too. Address supplies the correct date location. Steps supplies the entire sequence of roles, leaving the date location to the student. Both supplies location and roles. Mask suppresses the WEB role after the first step, keeping the original thresholds.",
        "",
        *table("Topic/Condition/Two/Three/Full/Gained/Lost", rows, 2),
        "Two and Three require exact prefixes. Full requires all tokens including stop. Changes compare source with free and other interventions with source. Free generation and restoration both reproduced every earlier response. Assisted replies receive no credit toward independent performance.",
        "",
    ]
