"""Does individual damage indicate where a cumulative cut can be repaired?"""

from statistics import fmean

import dense_card_layers as d
from followups import row

TITLE = "### Which layers preserve the effect of a one-word change in the evidence?"


def mean(values):
    return [fmean(col) for col in zip(*values, strict=True)]


def contrast(pairs, values):
    # One effect per exhibit. Each of the six layer groups has equal weight.
    deltas = [d.delta(values[hi], values[lo]) for hi, lo in pairs]
    return [mean(topic) for topic in zip(*deltas, strict=True)]


def compare(choices, observed):
    rows = []
    for by, pairs in choices.items():
        for metric in d.METRICS:
            values = contrast(pairs, observed[metric])
            rows.append(
                row(
                    by,
                    metric,
                    *d.r.interval([v[0] for v in values]),
                    *(f"{val:+.4f}" for val in mean(values)[1:]),
                )
            )
    return [
        "Use the original fitting selections. Within each layer group subtract the low layer’s effect from the high layer’s effect, then average the six groups equally. Positive sensitivity differences favor the high layers. The paired intervals resample 12 check exhibits 2,000 times.",
        "",
        "| Selected by | Check measure | Sensitivity difference | 95% interval | Midpoint difference | Cost difference |",
        "|---|---|---:|---|---:|---:|",
        *rows,
        "",
    ]


def split(part, base, records, observed):
    wide = mean(records[0])
    compact = mean(records[d.m.mask(base)])
    total = sum(mean(observed[d.HARM][j])[0] for j in range(26) if j not in base)
    rows = []
    for j in range(26):
        changes = []
        for metric in d.METRICS:
            if j in observed[metric]:
                changes.extend(f"{k:+.4f}" for k in mean(observed[metric][j]))
            else:
                changes.extend(["–"] * 3)
        rows.append(row(part, j, *changes))
    return [
        f"On {part} exhibits the sensitivity of wide Dual was {wide[0]:.4f} and that of the simulated Contrast cut was {compact[0]:.4f}. Summing the 20 individual damage estimates gives {total:.4f}. The simultaneous damage was {wide[0] - compact[0]:.4f}.",
        "",
        "| Split | Layer | Harm | Midpoint | Cost | Repair | Midpoint | Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not d.INPUTS.exists():
        return []
    d.inputs()
    lines = [
        TITLE,
        "",
        "The [layer experiment](ACTIVATIONS.md#does-the-same-layer-matter-before-and-after-other-layers-have-been-narrowed) uses 24 new names and 192 histories. It measures how strongly a wrong name shifts the odds toward requesting a new card. The observations and prompt format recur. Harm subtracts a one-layer cut from wide Dual. Repair subtracts Contrast from the model after restoring one layer. Each table uses these same subtraction orders for the preference midpoint and first-token loss. A negative cost change favors the model with more channels.",
        "",
        "All edits here are reversible gate interventions. Each layer change affects ten blocks of 256 channels. A restoration adds capacity and earns no deployment credit. Six layers already at full width have no repair entry.",
        "",
    ]
    if not d.FIT.exists():
        return [
            *lines,
            "The paired prompts are verified. Layer measurements are pending.",
            "",
        ]
    choices, records, observed = d.checked()
    base = d.base_layers()
    lines.extend(split("fitting", base, records, observed))
    rows = []
    for by, pairs in choices.items():
        for group, (hi, lo) in zip(d.candidates(base), pairs, strict=True):
            rows.append(row(by, ", ".join(map(str, group)), hi, lo))
    lines.extend(
        ["| Ranked by | Candidates | High | Low |", "|---|---|---:|---:|", *rows, ""]
    )
    if d.CHECK.exists():
        _, test, values = d.checked(True)
        lines.extend(compare(choices, values))
        lines.extend(split("check", base, test, values))
    return lines
