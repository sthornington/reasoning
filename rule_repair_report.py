"""Report paired weight and intervention checks with their independent controls."""

from statistics import mean

import rule_repair as m
from followups import row

n, r = m.n, m.r


def parts(values):
    if len(values) != 96:
        raise ValueError("Expected 12 four-prompt families per skill")
    return [[v for i, v in enumerate(values) if (i // 4) % 2 == j] for j in range(2)]


def effect(base, trial):
    changes = [v - u for u, v in zip(base, trial, strict=True)]
    if len(changes) != 48:
        raise ValueError("Missing question")
    return [
        sum(u > 0 for u in base),
        sum(v > 0 for v in trial),
        sum(u <= 0 < v for u, v in zip(base, trial, strict=True)),
        sum(v <= 0 < u for u, v in zip(base, trial, strict=True)),
        f"{mean(changes):+.3f}",
    ]


def report():
    if not m.DONE.exists():
        return []
    data = m.checked()
    scores = data["interventions"]
    entries, sensitivity, training, files, actions = [], [], [], [], []
    for k in m.RANKS:
        v = data["files"][k]
        web = data["panels"]["independent"][k]["all"]["start"]
        files.append(
            row(
                r.ALL[k],
                v["rank"],
                f"{v['adapter_parameters']:,}",
                f"{v['bytes']:,}",
                sum(web[::2]),
                sum(web[1::2]),
            )
        )
    for layer in data["layers"]:
        for k, v in layer["predicted"].items():
            training.append(
                row(
                    layer["site"],
                    r.ALL[k],
                    v["dimension"],
                    f"{v['rounded']:.3%}",
                    f"{v['response']:.6%}",
                    f"{v['error']:.3%}",
                )
            )
        for k in (*m.PROJECTIONS.values(), *m.RANKS):
            entries.append(
                row(
                    layer["site"],
                    r.ALL[k],
                    *(
                        f"{layer[t][k][0]:.3%}"
                        for t in ("web", "argument", "direct", "work")
                    ),
                    f"{layer['work'][k][1]:.3%}",
                )
            )
    for k in m.RANKS:
        probe = data["panels"]["independent"]
        baseline = probe["parent"]["margin"]
        for label, v in probe[k].items():
            delta = [b - a for a, b in zip(baseline, v["margin"], strict=True)]
            missing, seen = mean(delta[::2]), mean(delta[1::2])
            actions.append(
                row(
                    r.ALL[k],
                    label,
                    f"{missing:+.3f}",
                    f"{seen:+.3f}",
                    f"{missing - seen:+.3f}",
                )
            )
    for k, v in scores.items():
        if k in ("base", "parent"):
            label = {"base": "Recipient", "parent": "Calculation parent"}[k]
            v = {"all": v}
        else:
            label = r.ALL[k]
        for site, margins in v.items():
            baseline = scores["parent"] if site == "all" else v["all"]
            for task, a, b in zip(
                r.DOMAINS, parts(baseline), parts(margins), strict=True
            ):
                sensitivity.append(row(label, site, task, *effect(a, b)))
    return [
        "### Can a second projection restore calculation responses?",
        "",
        "The [repair experiment](ACTIVATIONS.md#can-we-restore-calculation-responses-while-leaving-search-inputs-alone) uses the same 2.69B recipient for each adapter. The independent activation test counts starts of web calls when a measurement is missing or already supplied. The [tool checks](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) require successful calls and decisions.",
        "",
        "| File | Rank | Added parameters | Added bytes | Missing /24 | Supplied /24 |",
        "|---|---:|---:|---:|---:|---:|",
        *files,
        "",
        "Each layer has 504 tool positions and 576 calculation positions. Dimension is the number of protected tool directions. Change measures squared displacement from the calculation adapter after rounding. Tool measures squared response and Work error measures squared response error on normalized training states. Each is relative to the corresponding squared norm of the calculation adapter.",
        "",
        "| Layer | File | Dimension | Change | Tool | Work error |",
        "|---:|---|---:|---:|---:|---:|",
        *training,
        "",
        "On separate inputs, compare squared response to the original calculation adapter at the same positions. Start and Argument use independent tool prompts, Direct uses direct puzzle inputs, and Work uses 384 states from 96 puzzles with checked work supplied. The last column measures squared error relative to the parent on those work inputs.",
        "",
        "| Layer | File | Start | Argument | Direct | Work | Work error |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *entries,
        "",
        "Replace one layer of the calculation parent, or all four. Show the mean change in the margin for starting a web lookup with evidence missing or supplied. Contrast subtracts the supplied change from the missing change.",
        "",
        "| File | Replaced | Missing | Supplied | Contrast |",
        "|---|---|---:|---:|---:|",
        *actions,
        "",
        "Each row marked all compares the listed file to the calculation parent. A numbered row compares that repair against itself with only one layer’s activation replaced by the reflection at the token that distinguishes the answers. Gain and loss use the sign of the correct-token margin against its alternative. Change measures the mean margin shift. These diagnostics supply the correct work and common answer prefix. [Free generation](reports/cognition.md#did-the-student-generate-the-correct-calculation-on-its-own) scores final answers separately.",
        "",
        "| File | Reflected site | Skill | Prior /48 | After /48 | Gain | Loss | Change |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *sensitivity,
        "",
    ]
