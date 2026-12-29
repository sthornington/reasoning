"""Aggregate prefix interventions and deployment checks without publishing work."""

from statistics import mean

import rule_prefix_edit as edit
from followups import row


def report():
    if not edit.DONE.exists():
        return []
    data = edit.checked()
    tables = []
    for i, score, screen, repeat, sizes in data["sites"]:
        if screen is None:
            continue
        tables.append(
            row(
                i,
                f"{score:.6f}",
                *(f"{v:.6f}" for v in screen),
                *(["—"] * 3 if repeat is None else [f"{v:.6f}" for v in repeat]),
                "—" if sizes is None else f"{min(sizes):.5f} to {max(sizes):.5f}",
            )
        )
    tests = data["tests"]
    comparisons = []
    for writer in edit.ex.ROLES:
        reference = tests[edit.PARENT][writer]
        for name in (edit.PARENT, *edit.ARMS):
            results = tests[name][writer]
            gain = [a[2] - b[2] for a, b in zip(reference, results, strict=True)]
            comparisons.append(
                row(
                    writer,
                    name,
                    sum(v[0] for v in results),
                    sum(v[1] for v in results),
                    f"{mean(v[2] for v in results):.6f}",
                    f"{mean(gain):+.6f}",
                    sum(v > 0 for v in gain),
                    sum(v < 0 for v in gain),
                    gain.count(0.0),
                )
            )
    return [
        "### Did the new weights follow the full student on arithmetic?",
        "",
        "The [prefix comparison](ACTIVATIONS.md#does-self-distillation-work-better-on-the-smaller-models-own-prefixes) uses During as an intermediate teacher and Shield as the starting file. Each layer's estimate comes from eight training families. Plus and minus measure reductions in divergence when the activation moves along or against the proposed change. Half is half their difference. Four other families select four layers. Check repeats the intervention on twelve unseen families. Norm shows the range of effective weight changes across the three exported edits.",
        "",
        "| Layer | Estimate | Plus | Minus | Half | Check plus | Check minus | Check half | Norm |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tables,
        "",
        "Each file now acts at all positions on the twelve check families. Own uses gradients on Shield's work. Source uses During's work. Permuted shuffles Own's input channels. Disagree counts different leading tokens from During on the same history. KL is the family mean divergence from During in nats per token. Gain is the reduction from Shield. Better, worse and tied count families by that reduction. These are supplied histories. Only independent answers test whether the model solves more problems.",
        "",
        "| Writer | File | Positions | Disagree | KL | Gain | Better | Worse | Tied |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *comparisons,
        "",
    ]
