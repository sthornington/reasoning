"""Audit role swaps on the reloaded 120B-trained files and original controls."""

import dense_operand_trial as probe
from followups import row

START = "**Can the reading and the cutoff exchange roles?**"


def split(hits):
    if not set(hits) <= set(range(probe.N)):
        raise ValueError("Unknown response index")
    ordinary = {i for i in hits if not i & 2}
    swapped = {i ^ 2 for i in hits if i & 2}
    return [
        len(ordinary),
        len(swapped),
        len(ordinary & swapped),
        len(ordinary - swapped),
        len(swapped - ordinary),
    ]


def report():
    stage = probe.stage()
    results = {}
    costs = []
    for name in (*stage.ARMS, probe.TEACHER):
        if not stage.marker(name).exists():
            continue
        cfg, data, measure = stage.experiment().checked(name)
        for order, d in data["trials"].items():
            if name == probe.TEACHER:
                results["120B " + order] = measure[order]
                params = size = buffers = "—"
            else:
                results[name] = measure[probe.t.FIRST]
                params, size = cfg["parameters"], cfg["bytes"]
                buffers = f"{sum(data['buffers'].values()):.2f}"
            costs.append(
                row(
                    name,
                    order,
                    params,
                    size,
                    buffers,
                    d["tokens"],
                    f"{d['seconds']:.2f}",
                )
            )
    if not results:
        return []
    rows, comparisons = [], []
    for name, d in results.items():
        rows.append(
            row(
                name,
                len(d["valid"]),
                len(d["correct"]),
                len(d["cited"]),
                *split(d["solved"]),
                *(len(d[q]) for q in ("signs", "quartets", "both", "groups")),
            )
        )
        if name not in stage.ARMS:
            continue
        k, arm = stage.ARMS[name]
        references = ["120B 24", "120B 768"]
        if arm != probe.JOINT:
            references.append(k + "-" + probe.JOINT)
        if arm == probe.fit.PRODUCT:
            references.append(k + "-" + probe.fit.DIRECT)
        for ref in references:
            if ref not in results:
                continue
            other = results[ref]
            comparisons.append(
                row(
                    name,
                    ref,
                    *(
                        i
                        for q in ("solved", "quartets")
                        for i in (
                            len(d[q] & other[q]),
                            len(other[q] - d[q]),
                            len(d[q] - other[q]),
                        )
                    ),
                )
            )
    lines = [
        START
        + " [Reverse the operands and the comparison word](ACTIVATIONS.md#does-the-comparison-track-the-order-of-its-operands) on twelve new stations. All 384 prompts count. Normal and Reversed require a complete answer with the reading first or the threshold first in the question. Both, Lost and Gained compare the two orders of exactly the same words. Signs requires all four verdicts correct. Full requires both citations as well on every reply. Eight also changes the card month. Stations require all 32.",
        "",
        "| File | Valid | Verdict | Cited | Normal /192 | Reversed /192 | Both | Lost | Gained | Signs /96 | Full /96 | Eight /48 | Stations /12 |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
    ]
    if comparisons:
        lines.extend(
            [
                "Missed counts successes by the reference absent from the file. Extra counts the reverse.",
                "",
                "| File | Reference | Shared replies | Missed | Extra | Shared quartets | Missed | Extra |",
                "|---|---|" + "---:|" * 6,
                *comparisons,
                "",
            ]
        )
    return [
        *lines,
        "The student is evaluated twice with generation order reversed. The two passes must give identical replies. Buffers include model, adapter, cache and compute allocations. Seconds measure one pass over all 384 prompts.",
        "",
        "| File | Pass or budget | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
