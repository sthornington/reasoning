"""Aggregate the answer intervention without disclosing inputs or activations."""

from statistics import mean

import answer_route as r
from followups import row


def impacts(rec, source):
    base = rec["parent"]
    good, bad = rec[source]["aligned"], rec[source]["reversed"]
    gain = r.differences(good, base)
    reverse = r.differences(bad, base)
    direction = r.differences(good, bad)
    return [
        f"{mean(gain):+.3f}",
        f"{mean(reverse):+.3f}",
        f"{mean(direction) / 2:+.3f}",
        sum(x > 0 for x in direction),
        sum(base["both"]),
        sum(good["both"]),
        sum(bad["both"]),
    ]


def report():
    if not r.DONE.exists():
        return []
    data = r.checked()
    lines = [
        "## Do activations from a wider student help compute a different answer?",
        "",
        "In the [answer intervention](ACTIVATIONS.md#can-the-smaller-model-convert-a-copied-input-into-a-different-answer) the changed answer token differs from both changed question tokens. The answer probe supplies the reference calculation and the common answer prefix. The copy control stops before the changed input appears in the calculation. All scores concern just one token on each side of a pair.",
        "",
        "We add half the difference of the wider worked model's down projection outputs to one example and subtract it from the other. Aligned and Reversed are changes in the margin for the correct token over the alternative, relative to the 1.71B worked model. Half gap is half their difference. Positive counts pairs where Aligned beats Reversed. The last three columns count pairs with both tokens correct. Discovery selected the layers on 16 pairs. Replication uses 32 fresh pairs.",
        "",
        "| Layers | Set | Probe | Aligned | Reversed | Half gap | Positive | Parent | Aligned both | Reversed both |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, ids in data["sites"].items():
        for label, size in r.SETS.items():
            for kind in ("answer", "copy"):
                rec = data[label][kind]
                lines.append(
                    row(
                        key + " " + ", ".join(map(str, ids)),
                        label + " /" + str(4 * size),
                        kind,
                        *impacts(rec, key),
                    )
                )
    lines += [
        "",
        "### Does the signal survive a fixed-size weight edit?",
        "",
        "The four refits replace both factors of four existing rank-eight adapters. Only earlier training examples enter the regression. No paired activations or donor model are available during evaluation. The replication cases also appear in the activation comparisons above. Each operation contributes eight pairs. See the separate [standalone reasoning and game checks](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate) and [tool trials](reports/cognition.md#did-calculation-training-preserve-tool-decisions-at-24-tokens).",
        "",
        "| File | Answer /32 | Margin | Copy /32 | Arithmetic /8 | Order /8 | Coordinate /8 | Correction /8 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    scored = {
        "2.69B worked": data["donor"]["replication"],
        "1.71B worked": {k: v["parent"] for k, v in data["replication"].items()},
        **{r.FILES[k]: v["panels"]["replication"] for k, v in data["edits"].items()},
    }
    for k, panel in scored.items():
        a = panel["answer"]
        lines.append(
            row(
                k,
                sum(a["both"]),
                f"{mean(a['margin']):+.3f}",
                sum(panel["copy"]["both"]),
                *(sum(a["both"][i : i + 8]) for i in range(0, 32, 8)),
            )
        )
    return [*lines, ""]
