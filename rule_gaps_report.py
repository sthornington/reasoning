"""Aggregate fixed-size bypass rankings and projection fitting diagnostics."""

from statistics import correlation, mean

import rule_gaps_fit as f
from followups import row


def stability(rows, measurements):
    splits = [f.effects(rows, measurements, part) for part in ("select", "check")]
    pairs = {}
    for kind in f.base.KINDS:
        pairs[kind] = [[r[0] for r in stats[kind]] for stats in splits]
    pairs["combined"] = [
        [mean(x) for x in zip(*(pairs[k][j] for k in f.base.KINDS), strict=True)]
        for j in range(2)
    ]
    a, b = [{layout: cost for cost, layout in f.ranking(s)} for s in splits]
    pairs["layouts"] = [list(a.values()), [b[k] for k in a]]
    return {name: correlation(x, y, method="ranked") for name, (x, y) in pairs.items()}


def report(cfg, data=None):
    source = f.read(f.gaps.DONE)["data"]
    if f.digest(source) != cfg["record"]:
        raise ValueError("Mismatched window costs")
    r = stability(f.gaps.config()[1], source["effects"])
    rows = []
    for label in f.LABELS:
        rec = cfg["choices"][label]
        for part in ("select", "check"):
            panel = rec[part]
            results = panel["details"]
            rows.append(
                row(
                    label,
                    part,
                    ", ".join(map(str, rec["blocks"])),
                    panel["rank"],
                    f"{panel['cost']:.4f}",
                    *(f"{results[k]['nats']:.4f}" for k in f.base.KINDS),
                    f"{sum(r['flips'] for r in results.values())}/{sum(r['n'] for r in results.values())}",
                )
            )
    lines = [
        "### Do independent bypass tests agree on which blocks to remove?",
        "",
        "We [bypassed 37 windows](ACTIVATIONS.md#can-causal-bypass-tests-place-smaller-gaps-through-the-model) in the original Project student. Each bypass removes one or two blocks from the computation. All 44 diagnostic prompts passed a self substitution and exact replay. The 22 prompts used for ranking and the separate 22 used for checking come from earlier calibration data. We evaluate each window separately. Combining seven gaps could amplify or cancel the effects.",
        "",
        "Each layout removes ten blocks. Least and Most minimize and maximize the normalized sum of seven separate divergences among 877 eligible layouts. Rank 1 has the smallest sum. General, Tool and Logic show mean next-token divergence from the original student in nats, before normalization. Changes counts how often a single bypass changed the most likely token across the seven windows. No teacher answers enter this ranking.",
        "",
        f"Spearman rank correlation between selection and check across the 37 individual windows was {r['general']:.3f} for general prompts, {r['tools']:.3f} for tool requests, {r['logic']:.3f} for logic and {r['combined']:.3f} for the equally weighted score. Across the 877 layouts it was {r['layouts']:.3f}. Each split uses just four general prompts, six requests and twelve logic prompts. Windows share blocks and layouts share windows, so these correlations describe the rankings without treating the observations as independent.",
        "",
        "| File | Split | Removed blocks | Rank | Sum | General | Tool | Logic | Changes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if data is not None:
        lines.extend(
            [
                f"The four reloaded exports each occupy {cfg['bytes']:,} bytes and have {f.base.PARAMETERS:,} parameters. Leastfit and Mostfit add seven corrections to the respective cuts. Each projection learns from the same {data['positions']:,} fitting positions in 44 prompts. The distributed fit uses GPU activations and the earlier single-gap fit uses CPU activations. Errors below divide the remaining error after quantization by the original size of the missing update. These are training errors. The [short tests](ACTIVATIONS.md#keep-short-replies-comparable-within-the-distributed-test) of these four files use fixed batch sizes after a token agreement check failed in an early run. Compare short-test times only within this group. See the separate decision and search tables for behavior.",
                "",
                "| File | Best gap | Mean gap error | Worst gap |",
                "|---|---:|---:|---:|",
                *[
                    row(
                        label + "fit",
                        *(f"{func(err.values()):.4f}" for func in (min, mean, max)),
                    )
                    for label, err in data["errors"].items()
                ],
                "",
            ]
        )
    import rule_gaps_transfer

    lines.extend(rule_gaps_transfer.report(cfg))
    return lines
