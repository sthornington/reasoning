"""Compare uncoupled interventions and fixed-count gate allocations."""

from itertools import product

import dense_pair_sweep as study
from followups import row

START = "**Where does the comparison fail during narrowing?**"


def counts(values, anchor, original):
    pairs, ref, old = (set(v["pairs"]) for v in (values, anchor, original))
    return [
        values["right"],
        len(pairs),
        len(pairs & ref),
        len(ref - pairs),
        len(pairs - old),
        len(old - pairs),
        values["flips"],
        values["other"],
        f"{values['worst']:.4f}",
        f"{values['kl']:.4f}",
    ]


def report():
    if not study.marker(study.FIT).is_file():
        return []
    training = study.checked(study.FIT)
    table = []
    for i, values in enumerate(training["scores"]):
        shifts = training["trades"]
        table.append(
            row(
                i,
                *(
                    f"{values[name]:.5f}"
                    for name in (
                        "rescue",
                        "damage",
                        study.LOCAL,
                        study.ISOLATED,
                        study.KL,
                    )
                ),
                *(
                    shifts[method][i]
                    for method in (study.LOCAL, study.ISOLATED, study.KL, study.RANDOM)
                ),
            )
        )
    lines = [
        START
        + " [Change three groups at one layer](ACTIVATIONS.md#which-layers-preserve-a-comparison-when-the-wrong-month-changes) using the wide Joint adapter throughout. On 64 fitting prompts, the score is the mean of the lower correct signed verdict margin across the two unrelated readings. Rescue adds three groups at the Guided cut. Damage measures the loss from removing three. Local averages the two. Isolated removes the rescue groups from Wide alone. KL uses the local change in divergence from Wide. The last four columns show the group transfers. Layer numbering starts at zero.",
        "",
        "| Layer | Rescue | Damage | Local | Isolated | KL | Local groups | Isolated groups | KL groups | Random groups |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]
    checks = []
    costs = [row(study.FIT, 64, 84, f"{training['seconds']:.2f}")]
    for stage in study.CHECKS:
        if not study.marker(stage).is_file():
            continue
        data = study.checked(stage)
        scores = data["metrics"]
        costs.append(row(stage, 96, len(scores), f"{data['seconds']:.2f}"))
        ref = scores[0]
        checks.append(row(stage, "wide", "uncut", *counts(ref, ref, ref)))
        for j, (layout, method) in enumerate(
            product((study.plan.GUIDED, study.plan.PEAK), study.RULES), 1
        ):
            item = scores[j]
            if method == study.BASE:
                old = item
            checks.append(row(stage, layout, method, *counts(item, ref, old)))
    if checks:
        lines.extend(
            [
                "**Does the layer choice transfer?** Original is the corresponding mask on the donor. Reverse undoes the direction of the local trades. Require the right highest-scoring token on both sides of a change in the relevant number. Kept and missed refer to Wide’s successful pairs. Gained and lost compare with Original. Flips count YES to NO or NO to YES changes when only the unrelated value changed. Other counts prompts where neither verdict wins. These are opening scores from temporary masks. They do not measure complete responses or file savings.",
                "",
                "| Panel | Mask | Rule | Right /96 | Pairs /48 | Kept | Missed | Gained | Lost | Flips /48 | Other | Score | KL |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *checks,
                "",
            ]
        )
    if study.marker(study.GUARD).is_file():
        record = study.checked(study.GUARD)
        costs.append(
            row(study.GUARD, 96, len(record["metrics"]), f"{record['seconds']:.2f}")
        )
        rows = []
        for j, (layout, method) in enumerate(
            product((study.plan.GUIDED, study.plan.PEAK), study.RULES), 1
        ):
            reason, tools, *kl = record["metrics"][j]
            rows.append(row(layout, method, reason, tools, *(f"{v:.5f}" for v in kl)))
        lines.extend(
            [
                "**Do the trades disrupt unrelated computations?** Compare top tokens and full vocabulary divergence with the uncut Joint donor on 48 reasoning and 48 tool histories. Entry, middle and end each cover 16 reasoning histories. The results concern one next token per history.",
                "",
                "| Mask | Rule | Reasoning same | Tool same | Entry KL | Middle KL | End KL | Tools KL |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return [
        *lines,
        "Each sweep repeats three interventions and verifies complete restoration of Wide. Timing includes repeated measurements and loading.",
        "",
        "| Panel | Prompts | Passes | Seconds |",
        "|---|---:|---:|---:|",
        *costs,
        "",
    ]
