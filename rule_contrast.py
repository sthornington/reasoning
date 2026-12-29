"""Factorial contrast aligned by candidate identity, for diagnosis only."""

import rule_strength as m
from followups import row

CONTRASTS = {
    "Original": (1, 0, 0, 0),
    "Rule": (1, -1, 0, 0),
    "Clues": (1, 0, -1, 0),
    "Joint": (1, -1, -1, 1),
}


def combine(identities, scores, weights):
    if len(identities) != len(scores) or len(scores) % 4 or len(weights) != 4:
        raise ValueError("Expected quartets")
    out = []
    for i, ids in enumerate(identities):
        if len(set(ids)) != 4 or len(ids) != 4 or len(scores[i]) != 4:
            raise ValueError("Ambiguous scores")
        values = [0.0] * 4
        for j, w in enumerate(weights):
            names = identities[i ^ j]
            if set(names) != set(ids):
                raise ValueError("Different candidates across changes")
            for h, name in enumerate(ids):
                values[h] += w * scores[i ^ j][names.index(name)]
        out.append([v / sum(map(abs, weights)) for v in values])
    return out


def report(data):
    from rule_strength_report import LABELS, solved

    rows = []
    for label, bench in m.PANELS.items():
        ids = m.identities(m.edit.swaps.cases(bench))
        for k in ("Isolated", "Removed", m.BASE, m.DOUBLE):
            v = data["scores"][label][k]
            results = [solved(combine(ids, v, mask)) for mask in CONTRASTS.values()]
            sets = [
                sum(i in a and i + 1 in a for i in range(0, 48, 2)) for a in results
            ]
            rows.append(row(label, LABELS[k], *map(len, results), sets[0], sets[-1]))
    return [
        "### Do the same channels respond to the combination of rule and clues?",
        "",
        "The [exploratory contrast](ACTIVATIONS.md#does-the-clue-signal-depend-on-the-interaction-of-two-changes) aligns four first-token scores by name. Rule subtracts scores from the opposite instruction. Clues subtracts the opposite clues. Joint keeps the interaction of both changes. Each of the 48 pairs requires two correct preferences among four names. A set requires all four answers from both instructions and both clue polarities. The joint contrast reuses the same four prompts for each set, so the 24 sets are the more useful unit. All panels informed this analysis.",
        "",
        "| Panel | Signal | Original | Rule | Clues | Joint | Original sets /24 | Joint sets /24 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
