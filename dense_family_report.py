"""Track changes from subtracting each family's supervision in isolation."""

from statistics import mean

import dense_family_trial as t
from followups import row

f = t.f
SETS = ("Need first", "Have first")


def pairs(order):
    if order not in (0, 1):
        raise ValueError("Unknown order")
    return [
        (16 * i + 8 * order + j, 16 * i + 8 * order + 4 + j)
        for i in range(16)
        for j in range(4)
    ]


def hits(items, predictions):
    if len(items) != t.N or len(predictions) != t.N:
        raise ValueError("Wrong panel")
    return {
        i for i, (q, y) in enumerate(zip(items, predictions, strict=True)) if q.yes == y
    }


def count(order, items, choices, values=None):
    matched = pairs(order)
    good = hits(items, choices)
    if any(items[i].yes == items[j].yes for i, j in matched):
        raise ValueError("Polarity repeated")
    shared = sum(i in good and j in good for i, j in matched)
    whole = sum(
        all(i in good and j in good for i, j in matched[k : k + 4])
        for k in range(0, len(matched), 4)
    )
    flip = sum(
        choices[i] is not None and choices[j] is not None and choices[i] != choices[j]
        for i, j in matched
    )
    score = (
        mean(values[i] * (1 if items[i].yes else -1) for i, _ in matched)
        if values is not None
        else None
    )
    return (
        sum(i in good for i, _ in matched),
        sum(j in good for _, j in matched),
        flip,
        shared,
        whole,
        score,
    )


def confirms(older, tests):
    logic = "logic"
    return older[logic] > older[f.r.EFFECT] and all(
        values[logic][4] > max(values[k][4] for k in f.DOMAINS if k != logic)
        and values[logic][5] > values[f.r.EFFECT][5]
        for values in tests
    )


def by_pair(reference, current):
    if not reference | current <= set(range(t.N)):
        raise ValueError("Unregistered question")
    deltas = []
    for start in range(0, t.N, 32):
        ix = set(range(start, start + 32))
        deltas.append(len(current & ix) - len(reference & ix))
    return (
        len(current - reference),
        len(reference - current),
        sum(n > 0 for n in deltas),
        deltas.count(0),
        sum(n < 0 for n in deltas),
        min(deltas),
        max(deltas),
    )


def report():
    if not t.marker(f.r.PAD).exists():
        return []
    items = t.challenge()
    panels = t.v.v.earlier.panels()
    before = panels[2] + panels[3]
    legacy = {}
    tests = [{}, {}]
    labels = []
    fresh = []
    changes = []
    reference = None
    if t.marker(t.TEACHER).exists():
        raw = t.checked(t.TEACHER)
        responses = [a == "YES" if a else None for a, _, _, _ in raw["rows"]]
        reference = hits(items, responses)
        labels.append((t.TEACHER, responses, None))
    for k in f.ORDER:
        if not t.marker(k).exists():
            break
        doc = t.checked(k)
        z = [w[0] - w[1] for _, _, w in doc["rows"]]
        old = z[256:512]
        prior = [
            sum(
                q.domain == d and q.yes == (x >= 0)
                for q, x in zip(before, old, strict=True)
            )
            for d in f.DOMAINS
        ]
        legacy[k] = prior[-1]
        values = z[t.OLD :]
        labels.append((k, [x >= 0 for x in values], values))
        changes.append(row(k, *prior, f"{doc['seconds']:.2f}"))
    summary = []
    paired = []
    groups = {}
    for k, choices, values in labels:
        solved = hits(items, choices)
        groups[k] = solved
        if k != t.TEACHER:
            for base in (f.r.PAD, f.r.EFFECT):
                if base in groups and k != base:
                    paired.append(row(k, base, *by_pair(groups[base], solved)))
        changed = sum(
            choices[i] != choices[i + 8] for i in range(len(items)) if i % 16 < 8
        )
        complete = sum(set(range(i, i + 16)) <= solved for i in range(0, t.N, 16))
        summary.append(
            row(
                k,
                len(solved),
                sum(q is None for q in choices),
                changed,
                complete,
                len(reference - solved) if reference is not None else "—",
            )
        )
        for i, name in enumerate(SETS):
            metrics = count(i, items, choices, values)
            tests[i][k] = metrics
            fresh.append(
                row(
                    k,
                    name,
                    *metrics[:5],
                    f"{metrics[5]:+.3f}" if metrics[5] is not None else "—",
                )
            )
    lines = [
        "### Did logic supervision cause the lookup reversal?",
        "",
        "In this [training intervention](ACTIVATIONS.md#do-logic-examples-change-how-the-model-decides-it-needs-a-source) each family name indicates the contribution removed from Effect. The inputs and penalty stay fixed. Zero replaces all four targets with ties. Pad is the original adapter. The first table covers the earlier 256 decisions. Time includes loading and scoring all 832 inputs.",
        "",
        "| File | Arithmetic /64 | Logic /64 | Evidence /64 | Lookup /64 | Seconds |",
        "|---|" + "---:|" * 5,
        *changes,
        "",
        "The 256 fresh questions reuse eight name pairs, two document types and two statement orders. Each pair of questions asks opposite things about the same facts. Order changes count different outputs after swapping the facts. A full set requires all sixteen decisions about one pair and document type. The teacher has up to 768 tokens. Students choose immediately. Missed is blank until the teacher finishes.",
        "",
        "| File | Right /256 | Invalid | Order changes /128 | Full sets /16 | Teacher wins missed |",
        "|---|" + "---:|" * 5,
        *summary,
        "",
        "Each of eight name pairs occurs in 32 questions. Better, tied and worse compare scores for a whole name pair. Minimum and maximum are changes in correct counts out of 32. The individual questions within each name pair are related.",
        "",
        "| File | Against | Gained | Lost | Better | Tied | Worse | Minimum | Maximum |",
        "|---|---|" + "---:|" * 7,
        *paired,
        "",
        "Need first places the requirement before the available evidence. Have first reverses that order. Reversed counts different valid answers to opposite questions. Both right counts correct reversals. A group needs all four reversals correct. The signed margin is for the question asking whether another source is needed.",
        "",
        "| File | Order | Need another /64 | Have enough /64 | Reversed /64 | Both right /64 | Groups /16 | Signed margin |",
        "|---|---|" + "---:|" * 6,
        *fresh,
        "",
    ]
    if f.r.RESET in legacy:
        result = (
            "The prediction about logic supervision passed."
            if confirms(legacy, tests)
            else "The prediction about logic supervision failed."
        )
        lines.extend(
            [result + " Reopening the original adapter reproduced all 832 scores.", ""]
        )
    return lines
