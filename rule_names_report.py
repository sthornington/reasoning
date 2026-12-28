"""Distinguish following logical roles from following the names in those roles."""

from collections import Counter
from statistics import mean

import rule_names as m
import rule_report
from followups import row

r = m.r


def summary(qs, rows, rates):
    observations = []
    for q, v in zip(qs, rows, strict=True):
        if q.uid != v["uid"]:
            raise ValueError("Unaligned name rotation")
        if q.domain != "logic":
            continue
        names = m.roles(q.prompt)
        best = max(rates[n] for n in names)
        count = sum(rates[n] == best for n in names)
        answer = v["pred"].strip().casefold() if v["done"] else ""
        selected = next((n for n in names if n.casefold() == answer), None)
        observations.append((q, names, selected, count, best))
    if len(observations) != 1152:
        raise ValueError("Incomplete name rotations")
    scores = []
    for j in range(48):
        choices = observations[j::48]
        positions = Counter()
        words = Counter()
        correct = preference = 0
        for q, names, v, count, best in choices:
            if v is not None:
                positions[names.index(v)] += 1
                words[v] += 1
                correct += int(v == q.answer)
                if rates[v] == best:
                    preference += 12 // count
        scores.append(
            [
                correct,
                24 - sum(words.values()),
                int(correct == 24),
                max(positions.values(), default=0),
                max(words.values(), default=0),
                preference / 12,
            ]
        )
    # Four instruction and clue variants of a single problem stay together.
    return [
        [sum(v) for v in zip(*scores[j : j + 4], strict=True)]
        for j in range(0, len(scores), 4)
    ]


def comparison(base, file):
    deltas = [(b[-1] - a[-1]) / 96 for a, b in zip(base, file, strict=True)]
    return [
        f"{mean(deltas):+.2%}",
        sum(v > 0 for v in deltas),
        sum(v < 0 for v in deltas),
    ]


def reversals(qs, data):
    """Keep both instructions and both clue sets under the same assignment."""
    hits = {v["uid"]: v["correct"] for v in data["rows"]}
    result = rule_report.scored(qs, data, hits, "logic")
    if result["n"] != 288:
        raise ValueError("Incomplete reversal rotations")
    return result["scores"][2:4] + [len(result["groups"])]


def report():
    if not m.marker(r.BASE).exists():
        return []
    m.verified_tokens(m.read(m.INPUTS))
    _, rates = m.training()
    panels, pairs = {}, []
    for k in m.FILES:
        if not m.marker(k).exists():
            continue
        data = m.checked(k)
        panels[k] = summary(m.questions(), data["rows"], rates)
        pairs.append(row(r.MODELS[k], *reversals(m.questions(), data)))
    rows = []
    for k, values in panels.items():
        right, invalid, all_ok, roles, names, preferred = map(
            sum, zip(*values, strict=True)
        )
        rows.append(
            row(
                r.MODELS[k],
                right,
                invalid,
                all_ok,
                f"{roles / 1152:.2%}",
                f"{names / 1152:.2%}",
                f"{preferred / 1152:.2%}",
                *comparison(panels[r.BASE], values),
            )
        )
    return [
        "### Does the answer track the role or the name?",
        "",
        "The [name rotation](ACTIVATIONS.md#does-the-model-follow-a-persons-name-when-the-logical-roles-rotate) replays the original batch and then applies every other permutation to the same 48 logic questions. Each of the four names fills the winning role six times in 24. There are only 12 independent problem families. Each file runs on its own with a 24-token limit.",
        "",
        "All counts questions correct under every permutation. Role measures the fraction agreeing with the most frequent choice of logical role on each question. Name measures the fraction agreeing with the most frequent literal name. Invalid covers choices outside the four names. Favored counts choices of the name with the highest fraction of correct labels among its appearances in the verified teaching pairs. Split ties equally. A valid choice based only on role scores 25% on this measure. Change compares the favored fraction with the unedited recipient. Higher and lower count families with a change in either direction.",
        "",
        "| File | Correct /1152 | Invalid | All /48 | Role | Name | Favored | Change | Higher /12 | Lower /12 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each name assignment also tests two ways to reverse the correct answer. Hold the clues fixed and change the required count, or hold the count fixed and negate the clues. A pair requires both correct answers. A complete set requires all four answers with the same name assignment. The 24 assignments per family share the same underlying puzzle.",
        "",
        "| File | Both instructions /576 | Both clue sets /576 | Complete sets /288 |",
        "|---|---:|---:|---:|",
        *pairs,
        "",
    ]
