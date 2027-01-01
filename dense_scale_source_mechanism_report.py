"""Compare where a matched change affects search versus an immediate verdict."""

from itertools import permutations
from math import isclose
from statistics import fmean

import dense_scale_source_mechanism as m
from dense_channel_report import table
from followups import row

TITLE = "**Where does the extra card change the decision?**"
BITS = (1, 2, 4)


def milestones():
    for pos in m.POSITIONS:
        for layer in m.native.LAYERS:
            yield m.marker(layer, pos)


def contributions(scores):
    if len(scores) != 8:
        raise ValueError("Incomplete exchange")
    pieces = dict.fromkeys(BITS, 0.0)
    for order in permutations(BITS):
        at = 0
        for bit in order:
            pieces[bit] += (scores[at | bit] - scores[at]) / 6
            at |= bit
    if not isclose(sum(pieces.values()), scores[-1] - scores[0], abs_tol=1e-7):
        raise ValueError("Unattributed change")
    return list(pieces.values())


def describe(data, layer):
    changes = [contributions([s for s, _ in line]) for line in data]
    effect = fmean(x[-1][0] - x[0][0] for x in data)
    means = [fmean(x) for x in zip(*changes, strict=True)]
    flips = [
        [w for _, w in x]
        for x in data
        if x[0][1] in m.VERDICT and x[7][1] in m.c.s.SOURCES
    ]
    decisions = []
    for bit in BITS:
        decisions.append(sum(x[bit] in m.c.s.SOURCES for x in flips))
        decisions.append(sum(x[7 ^ bit] in m.VERDICT for x in flips))
    conclusion = "diagnostic"
    if layer in (5, 24):
        signs = [
            (a - b) * (1 if layer == 5 else -1)
            for a, b in zip(decisions[:2], decisions[4:], strict=True)
        ]
        conclusion = (
            "opposes"
            if min(signs) < 0
            else "inconclusive"
            if min(signs) == 0
            else "supports"
        )
    return [*(f"{x:.4f}" for x in (effect, *means)), len(flips), *decisions, conclusion]


def correct(data, labels):
    subset = [
        (x, g)
        for x, g in zip(data, labels, strict=True)
        if x[0][1] in m.VERDICT and x[7][1] in m.c.s.SOURCES
    ]
    return [len(subset), *(sum(x[k][1] == g for x, g in subset) for k in (*BITS, 7))]


def report():
    effects, starts = [], []
    for pos in m.POSITIONS:
        for layer in sorted(m.native.LAYERS):
            if not m.marker(layer, pos).is_file():
                continue
            data = m.checked(layer, pos)
            for i, name in enumerate((m.c.HELD, m.c.REAL)):
                items = data[i * m.c.ROWS : (i + 1) * m.c.ROWS]
                effects.append(row(name, pos, layer, *describe(items, layer)))
                truth = [
                    m.c.s.SOURCES[gold]
                    for label, _, _, _, gold, _ in m.c.cases()
                    if label == name
                ]
                starts.append(row(name, pos, layer, *correct(items, truth)))
    if not effects:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#where-does-a-third-card-become-a-premature-decision). Each comparison substitutes the hidden states of the equally long note for those of the unrelated card. All endpoints repeat the earlier first-token choices. We checked the identical prefix, both full exchanges, self swaps and restoration.",
        "",
        "Shift measures the average increase in the best lookup score minus the best verdict score, across 72 prompts per row. The signed contributions of the changed span, following text and final position average over all six orders of substitution.",
        "",
        "Flips counts prompts that started a verdict with a card and a lookup with a note. For each region, Ask counts cases where swapping only that region into the card prompt starts a lookup. End counts cases where putting that region back in the note state restores a verdict. Support requires a strict win for the span over the final position at layer 5, or the opposite at layer 24, in both directions. Each row is assessed separately. These are openings only.",
        "",
        *table(
            "Panel/Place/Layer/Shift/Span/Text/Final/Flips/Span ask/Span end/Text ask/Text end/Final ask/Final end/Prediction",
            effects,
            2,
        ),
        "Among the same flips, how many began the correct source command after swapping only the span, following text, final token or the complete state? The full swap reproduces the note. We score neither the rest of the command nor its execution in this replay.",
        "",
        *table(
            "Panel/Place/Layer/Flips/Span correct/Text correct/Final correct/Full correct",
            starts,
            2,
        ),
    ]
