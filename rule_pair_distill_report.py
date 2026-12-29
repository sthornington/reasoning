"""Summarize recovery on both sides of the matched changes."""

from statistics import fmean

import rule_pair_distill as p
from followups import row


def report():
    if not p.DONE.is_file():
        return []
    data = p.records()
    prior = p.s.records()
    base = prior["files"][p.PARENT]
    diagnostics = []
    scores = []
    train = []
    for name, values in [
        (p.mix.WIDE, data["wide"]),
        (p.PARENT, data["start"]),
        *((k, v["diagnostic"]) for k, v in data["files"].items()),
    ]:
        for skill, records in values.items():
            a, b, hi, lo = zip(*records, strict=True)
            diagnostics.append(
                row(
                    name,
                    skill,
                    len(a),
                    sum(a),
                    sum(b),
                    f"{fmean(hi):.4f}",
                    f"{fmean(lo):.4f}",
                )
            )
    for name, v in data["files"].items():
        z = list(zip(*v["losses"], strict=True))
        train.append(row(name, *(f"{fmean(c):.5f}" for c in z)))
    for split in p.trade.m.STAGES:
        reference = p.trade.hits(prior[split]["base"])
        start = p.trade.hits(base["tests"][split])
        for name, v in [(p.PARENT, base), *data["files"].items()]:
            hits = p.trade.hits(v["tests"][split])
            for k in p.trade.FAMILIES:
                a, b, c = reference[k], start[k], hits[k]
                scores.append(
                    row(
                        split,
                        name,
                        k,
                        len(a),
                        len(c),
                        len(a & c),
                        len(a - c),
                        len(c - b),
                        len(b - c),
                    )
                )
    layers = data["sites"]
    return [
        "### Did learning paired changes preserve decisions inside Path?",
        "",
        f"The [paired training protocol](ACTIVATIONS.md#can-the-smaller-file-learn-which-internal-change-goes-with-a-new-answer) leaves Path's {base['parameters']:,} parameters, {base['bytes']:,} deployment bytes and {base['adapter']:,} adapter bytes unchanged. High targets layers {', '.join(map(str, layers['high']))}. Low targets {', '.join(map(str, layers['low']))}. Reverse flips the High target. Answers uses only the shared action and reasoning losses. All four started from the same compressed file and passed reload and rollback tests.",
        "",
        "The losses are averages of 32 updates per file. The direction cost is one minus the signed cosine. Answers gives that term zero weight.",
        "",
        "| Fit | Tool loss | Tool direction | Puzzle loss | Puzzle direction |",
        "|---|---:|---:|---:|---:|",
        *train,
        "",
        "On the six reserved batches, Decision requires both next tokens at the first different target, or the first token for unchanged actions. Complete requires all tokens of both responses given correct prefixes. Cosines compare the paired residual differences with During. These prompts were withheld from this fit but were available to During. Same and Change concern tool trajectories.",
        "",
        "| File | Type | Pairs | Decision | Complete | High cosine | Low cosine |",
        "|---|---|---:|---:|---:|---:|---:|",
        *diagnostics,
        "",
        "The two previous intervention panels supply correct histories. Kept and missed refer to Half High, gained and lost to the unrefitted Path file. Search requires all actions in a case. The autonomous comparisons below test full executions.",
        "",
        "| Split | File | Skill | Half High | Solved | Kept | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *scores,
        "",
    ]
