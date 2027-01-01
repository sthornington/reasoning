"""Attribute missing verdict openings and malformed evidence to generation steps."""

from collections import Counter

import dense_three_order_report as prior
import dense_three_verdict_trace as trace
from dense_channel_report import table
from followups import row

TITLE = "**Why do evidence decisions start with a different answer alphabet?**"
ANCHOR = "why-do-evidence-decisions-start-with-a-different-answer-alphabet"
YES, NO = 57445, 14089
LETTER = (1349, 1398)
STEPS = (
    "catalog",
    "web",
    "detector",
    "position",
    "logits",
    "wrong",
    "space",
    "card",
    "value",
    "stop",
    "exact",
)


def milestones():
    for c in trace.f.CUTS:
        yield trace.marker(c)


def verdict(gold, ids, text, observed):
    v, reason = observed[0]
    if v[3] in (0, 1):
        return ("catalog", "web")[v[3]]
    if v[3] != 2 or not gold.startswith(("YES ", "NO ")):
        raise ValueError("Invalid verdict history")
    want = YES if gold.startswith("YES ") else NO
    if ids[0] not in (YES, NO):
        if reason not in ("detector", "position", "logits"):
            raise ValueError("Unexpected output")
        return reason
    if ids[0] != want:
        return "wrong"
    if list(ids[1:2]) != [1032]:
        return "space"
    parts = text.strip().split()
    target = gold.split()
    if parts[1:2] != target[1:2]:
        return "card"
    if parts[2:3] != target[2:3]:
        return "value"
    return "exact" if text.strip() == gold and ids[-1] == 2 else "stop"


def counts(samples):
    buckets = Counter()
    facts = Counter()
    for q, (ids, text), record in samples:
        v, _ = record[0]
        outcome = verdict(q["gold"], ids, text, record)
        buckets[outcome] += 1
        want = YES if q["gold"].startswith("YES ") else NO
        facts["n"] += 1
        facts["valid"] += v[1] in (YES, NO)
        facts["proposed"] += v[1] == want
        facts["suppressed"] += v[1] == want and v[2] != want
        facts["letters"] += v[2] in LETTER
        facts["emitted"] += v[2] == want
        facts["same"] += v[7] == v[8] and v[3] == 2
        facts["edge"] += max(v[7], v[8]) + 2 >= len(q["seq"]) and v[3] == 2
    return [buckets[k] for k in STEPS], [
        facts[k]
        for k in (
            "n",
            "valid",
            "proposed",
            "suppressed",
            "emitted",
            "letters",
            "same",
            "edge",
        )
    ]


def results(c):
    questions, targets, _ = prior.teacher()
    teacher = {j + 384 * i for i, v in enumerate(targets) for j in v[1]}
    t = trace.parent
    raw = t.trial.stage(c).checked(t.PANEL, trace.BASE)[0]
    rows = list(trace.records(c))
    split = []
    facts = []
    for group in ("All", "Teacher"):
        sample = [
            (dict(q, seq=x[2:]), item, observed)
            for i, (q, x, item, observed) in enumerate(
                zip(questions[0] + questions[1], trace.inputs(), raw, rows, strict=True)
            )
            if q["gold"].startswith(("YES ", "NO "))
            and (group == "All" or i in teacher)
        ]
        buckets, info = counts(sample)
        if len(sample) != (192 if group == "All" else 114) or sum(buckets) != len(
            sample
        ):
            raise ValueError("Incomplete verdict counts")
        split.append(row(c, group, *buckets))
        facts.append(row(c, group, *info))
    return split, facts


def report():
    cuts = [c for c in trace.f.CUTS if trace.marker(c).exists()]
    if not cuts:
        return []
    items = [results(c) for c in cuts]
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Every generated token and initial comparison signal matched the original run. All covers 192 questions needing a verdict. Teacher restricts the comparison to 114 the direct teacher answered exactly. Each question enters one column according to the first difference. Catalog and Web indicate a different operation. Position means a required number would run past the context. Logits means a valid token lost after its increment. Wrong is an incorrect yes or no. Card and Value compare the output fields in sequence.",
        "",
        *table(
            "File/Subset/Catalog/Web/Detector/Position/Logits/Wrong/Space/Card/Value/Stop/Exact",
            [r for rows, _ in items for r in rows],
            2,
        ),
        "Valid counts valid proposed verdicts. Proposed and Emitted require the correct sign. Suppressed counts correct proposals lost at output. Letters counts actual A or B openings. Same means the two numbers used the same position and Edge means at least one span was incomplete when a verdict was selected.",
        "",
        *table(
            "File/Subset/Total/Valid/Proposed/Suppressed/Emitted/Letters/Same/Edge",
            [r for _, rows in items for r in rows],
            2,
        ),
    ]
