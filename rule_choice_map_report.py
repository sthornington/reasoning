"""Report how much an intervention changes exact complete responses."""

from statistics import mean

import rule_choice_files as f
from followups import row

c = f.c


def counts(base, value):
    cells = []
    for k in c.SKILLS:
        scores = value[k]
        cells.extend(
            [
                len(c.hits(scores)),
                *c.change(base[k], scores),
                f"{mean(x[1] for x in scores):.4f}",
            ]
        )
    return cells


def groups(ids):
    return ", ".join(map(str, ids)) or "None"


def report():
    if not f.DONE.is_file():
        return []
    data = f.checked()
    winner = data["winner"]
    tests = []
    singles = []
    for stage in c.STAGES:
        sample = data["cohorts"][stage]
        base = sample["baseline"]
        tests.append(row(stage, "Shield", "None", "None", *counts(base, base)))
        for key, edit in sample["tests"].items():
            remove, add = data["choices"][key]
            tests.append(
                row(stage, key, groups(remove), groups(add), *counts(base, edit))
            )
        plans = c.singles()
        for name, edit in sample["singles"].items():
            singles.append(
                row(
                    name, "Remove" if plans[name][0] else "Restore", *counts(base, edit)
                )
            )
    files = []
    for name, key in zip(f.ARMS, (winner, "trim"), strict=True):
        info = data["files"][name]
        files.append(
            row(
                name,
                key,
                info["widths"][c.SITE],
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
            )
        )
    return [
        "### How well does ranking whole decisions predict damage?",
        "",
        "The [layer 23 study](ACTIVATIONS.md#can-a-direct-test-of-complete-decisions-rank-the-same-groups-better) changes groups throughout each forward pass. Each sample contains 32 products and 32 tool actions. A correct decision requires the top prediction to match every token through stop given the preceding correct text. These training diagnostics do not measure independent interactions. Gains and losses refer to Shield on that sample. Loss is mean cross entropy in nats per token, averaged equally over responses.",
        "",
        f"The first sample chose {winner} from six exchanges. The r and a indices identify consecutive triples of removals and additions, with zero the best triple under individual ranking. Trim removes only the top removal triple. Swap and prior-trim use the earlier single-position ranking. Check uses a separate sample and leaves the choice fixed.",
        "",
        "| Sample | Plan | Remove | Restore | Products | Gains | Losses | Loss | Tools | Gains | Losses | Loss |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tests,
        "",
        "Reloading each packed file and its adapter reproduced the selected predictions on both samples. Width counts intermediate channels at layer 23. Parameters and bytes include the adapter.",
        "",
        "| File | Plan | Width | Parameters | Bytes |",
        "|---|---|---:|---:|---:|",
        *files,
        "",
        "The individual interventions below use only the selection sample. Group indices refer to the original packed order. Each group contains 256 channels.",
        "",
        "| Group | Intervention | Products | Gains | Losses | Loss | Tools | Gains | Losses | Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *singles,
        "",
    ]
