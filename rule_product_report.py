"""Separate correct response changes from shortcut decisions in the four-way test."""

import math
from statistics import mean

import rule_product as m
from followups import row

r = m.r
LABELS = {
    "base": "Recipient",
    "ideal": "Both supplied",
    "gate": "Gate supplied",
    "content": "Name direction supplied",
    "learnt": "Fitted product before packing",
    **r.PHYSICAL,
}


def statistics(values):
    if len(values) % 4 or not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Unaligned contrasts")
    cases = list(zip(*(values[j::4] for j in range(4)), strict=True))
    parts = [
        [
            (a + b + c + d) / 4,
            (-a + b - c + d) / 4,
            (a + b - c - d) / 4,
            (a - b - c + d) / 4,
        ]
        for a, b, c, d in cases
    ]
    energy = [sum(v * v for v in x) for x in zip(*parts, strict=True)]
    total = sum(energy)
    if not math.isclose(4 * total, sum(v * v for v in values), rel_tol=1e-8):
        raise ValueError("Non-orthogonal scores")
    return {
        "hits": sum(v > 0 for v in values),
        "complete": sum(min(group) > 0 for group in cases),
        "shortcut": sum(max(a, c) < 0 < min(b, d) for a, b, c, d in cases),
        "constant": sum(
            max(a, d) < 0 < min(b, c) or max(b, c) < 0 < min(a, d)
            for a, b, c, d in cases
        ),
        "one": mean(values[::2]),
        "three": mean(values[1::2]),
        "share": [v / total if total else 0 for v in energy],
    }


def summary():
    labels = {
        "discovery": "3.22B discovery",
        r.INTACT: "3.22B repeat",
        r.BASE: "2.69B repeat",
    }
    records = []
    for k, panel in m.s.checked().items():
        for j, name in enumerate(r.DOMAINS):
            v = statistics(
                [x for i, x in enumerate(panel["base"]) if (i // 4) % 2 == j]
            )
            records.append(
                row(
                    labels[k],
                    name,
                    v["hits"],
                    v["complete"],
                    v["shortcut"],
                    v["constant"],
                    *(f"{z:.2%}" for z in v["share"]),
                )
            )
    return records


def report():
    if not m.s.DONE.exists():
        return []
    lines = [
        "### Does the answer follow the requested rule or a shortcut?",
        "",
        "These exploratory comparisons use the unedited margins at the first token where the two candidates differ. Whole requires the correct preference on every version of the family. Shortcut requires the maximum-count name or letters in clue order on all four versions. Fixed requires the same preference regardless of the rule or clues. A tie cannot count as a win.",
        "",
        "For each family, express the four logit differences relative to the same candidate. Decompose them into the mean, the rule effect, the clue effect and the interaction between the two changes. The percentages partition their sum of squares. Rule and Clues each follow only one change. The interaction follows both. Its sign can be wrong. These percentages are not accuracies.",
        "",
        "| Panel | Task | Right /48 | Whole /12 | Shortcut /12 | Fixed /12 | Interaction | Clues | Rule | Fixed preference |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *summary(),
        "",
    ]
    if not m.DONE.exists():
        return lines
    cfg, data = m.verified()
    details, signals = [], []
    for split, measurements in data["measurements"].items():
        a, b = data["details"][split]["gate"], data["details"][split]["evidence"]
        signals.append(
            row(
                split.capitalize(),
                f"{mean(a[::2]):+.3f}",
                f"{mean(a[1::2]):+.3f}",
                sum(u > v for u, v in zip(a[::2], a[1::2], strict=True)),
                f"{mean(b):+.3f}",
                sum(v > 0 for v in b),
                statistics(b)["complete"],
            )
        )
        for k, label in LABELS.items():
            v = statistics(measurements[k])
            details.append(
                row(
                    split.capitalize(),
                    label,
                    f"{v['one']:+.3f}",
                    f"{v['three']:+.3f}",
                    sum(x > 0 for x in measurements[k][::2]),
                    sum(x > 0 for x in measurements[k][1::2]),
                    v["hits"],
                    v["complete"],
                    v["shortcut"],
                    v["constant"],
                )
            )
    ch = data["channels"]
    lines += [
        "### Can a gate combine the requested count with evidence for a name?",
        "",
        f"The [physical edit](ACTIVATIONS.md#can-the-last-feed-forward-layer-combine-a-rule-with-the-evidence-for-each-name) replaces 24 of the 6,144 feed-forward channels in layer 25. They occupy part of block {ch['block']} and accounted for {ch['share']:.6%} of the sum of squared individual contributions across {ch['positions']} activation samples. The fit uses {ch['examples'] // 2} correct opposing teacher pairs and zero targets on other training prompts. Each file retains {cfg['parameters']:,} parameters and {cfg['bytes']:,} bytes. Only the designated rows and one packed output block may change. Each deployed result requires reloading the physical weights and checking rollback.",
        "",
        "The gate target is one when a single statement should hold and zero when three should hold. The evidence target is +8 in favor of the single-statement answer, independent of the instruction. We project the fitted content onto that signed contrast, scaled by the residual RMS. A positive value favors the right direction on a request for one. Both columns of gate responses use the same fitted gate.",
        "",
        "Ordered counts how often the gate is larger when asked for one than for three with the same clues. This can hold even if the difference is too small to change the decision. All positive requires the fitted evidence to favor the single-statement name on all four versions, regardless of the instruction.",
        "",
        "| Panel | Gate, one requested | Gate, three requested | Ordered /24 | Mean evidence | Positive /48 | All positive /12 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *signals,
        "",
        "The first two margin columns use the actual requested answer as the positive direction. The supplied conditions insert correct information at the last position. These measure where fitting breaks down. Only physical files receive free-generation credit. The unencoded intervention leaves the rest of the down projection untouched. The re-encoding and removal controls account for quantization and channel deletion separately.",
        "",
        "| Panel | Intervention | One margin | Three margin | One right /24 | Three right /24 | Right /48 | Whole /12 | Shortcut /12 | Fixed /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]
    return lines
