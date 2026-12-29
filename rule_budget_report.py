"""Summarize the allocation choices and their transfer to a second sample."""

from statistics import mean

import rule_budget_files as f
from followups import row

b = f.b


def summary(values, baseline):
    changes = [b.choice.change(baseline[k], values[k]) for k in b.SKILLS]
    return [
        sum(len(b.choice.hits(values[k])) for k in b.SKILLS),
        sum(n for n, _ in changes),
        sum(n for _, n in changes),
        max(n for _, n in changes),
    ]


def allocation(budget, decision):
    return " / ".join(str(n) for n in b.OPTIONS[budget][decision])


def solved(record):
    return {(skill, i) for skill, rows in record.items() for i in b.choice.hits(rows)}


def interaction(base, alone, combined):
    """Test losses missed by the union of exact two-layer interventions."""
    initial = solved(base)
    failed = set().union(*(initial - solved(step) for step in alone))
    lost = initial - solved(combined)
    return (
        len(initial),
        len(failed),
        len(lost),
        len(failed & lost),
        len(lost - failed),
        len(failed - lost),
        len(initial - (lost | failed)),
    )


def report():
    areas, details, sites, files, changes = [], [], [], [], []
    for study in f.STUDIES:
        if not study.DONE.is_file():
            continue
        data = study.checked()
        n = study.budget if not study.prior else f"{study.budget} aligned"
        for pair, step in zip(b.pairs(), data["trials"], strict=True):
            cells = []
            for mode, pick in zip(f.MODES, step["choice"], strict=True):
                cells.extend(
                    [
                        allocation(study.budget, pick),
                        *[
                            summary(v, data["baseline"]["selection"])[2]
                            for v in step[mode]
                        ],
                    ]
                )
            sites.append(row(n, *pair, *cells))
        for mode, name in enumerate(study.ARMS):
            v = data["files"][name]
            selected = [step["alone"][step["choice"][mode]] for step in data["trials"]]
            changes.append(
                row(
                    name,
                    *interaction(
                        data["baseline"]["selection"], selected, v["tests"]["selection"]
                    ),
                )
            )
            files.append(
                row(
                    name,
                    f"{v['parameters']:,}",
                    f"{v['bytes']:,}",
                    f"{v['adapter']:,}",
                    ", ".join(str(w // b.cut.BLOCK) for w in v["widths"]),
                )
            )
        for stage in b.STAGES:
            base = data["baseline"][stage]
            for name, result in [
                ("During", base),
                *((k, v["tests"][stage]) for k, v in data["files"].items()),
            ]:
                areas.append(row(n, stage, name, *summary(result, base)))
                for key in b.SKILLS:
                    scores = result[key]
                    details.append(
                        row(
                            n,
                            stage,
                            name,
                            key,
                            len(b.choice.hits(scores)),
                            *b.choice.change(base[key], scores),
                            f"{mean(v for _, v in scores):.4f}",
                        )
                    )
    if not files:
        return []
    return [
        "### Where can the wider student afford to lose channels?",
        "",
        "The [allocation test](ACTIVATIONS.md#does-the-placement-of-a-large-cut-depend-on-which-layers-have-already-changed) starts with During. Alone picks cuts for each pair of layers independently. Joint repeats the choices with the later cuts in place. Both keep the original precision and slice the same rank-four adapters. Budget gives the average groups left per layer. Each group contains 256 feed-forward channels. File totals include the adapter. The [aligned repeat](ACTIVATIONS.md#does-aligning-the-work-boundary-change-the-physical-cuts) keeps the same candidates and appends the controller tokens to the arithmetic and ordering prefixes.",
        "",
        "| Deployment | Parameters | Bytes | Adapter bytes | Groups retained from layer 0 to 25 |",
        "|---|---:|---:|---:|---|",
        *files,
        "",
        "Selection and Check use 48 responses each. The scores require every predicted token through stop to match, given the preceding correct tokens. For logic, riddles, arithmetic and ordering the prior work is also supplied. These are internal diagnostics. Check uses separate examples after freezing all choices. Gains and losses refer to the starting file on that sample. Worst is the highest loss count across the six skills.",
        "",
        "| Budget | Sample | File | Solved /48 | Gained | Lost | Worst /8 |",
        "|---|---|---|---:|---:|---:|---:|",
        *areas,
        "",
        "For each exported plan, we also tested each of its thirteen layer pairs in isolation, including the pairs chosen jointly. On the selection sample, Flagged counts During successes broken by any of those interventions. Lost counts those broken by the assembled file. Both appears in both sets. Only combined counts new failures that no individual intervention revealed. Only isolated counts warnings that vanished. Neither counts successes preserved by every intervention and the assembled file. These are exploratory counts. Small accumulated changes can cross a decision threshold without implying a particular interaction mechanism.",
        "",
        "| File | During correct | Flagged | Lost | Both | Only combined | Only isolated | Neither |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        "The layer table gives the chosen numbers to remove at A and B. Each subsequent count is the number of lost responses across all skills for a candidate allocation. Even splits the cuts equally. More at B and More at A put the heavier cut on the named layer. The selection rule first minimizes the worst loss count on any one skill, so the chosen allocation can have higher total losses. Rows follow the order of the joint search.",
        "",
        "| Budget | A | B | Alone A / B | Even | More at B | More at A | Joint A / B | Even | More at B | More at A |",
        "|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|",
        *sites,
        "",
        "The final column reports cross entropy in nats per token with equal weight per response.",
        "",
        "| Budget | Sample | File | Skill | Solved /8 | Gained | Lost | Nats |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *details,
        "",
    ]
