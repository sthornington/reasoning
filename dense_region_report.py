"""Compare the value of protecting each region alone and under other cuts."""

from itertools import product

import dense_pair_report as prior
import dense_region_sweep as study
from followups import row

START = "**Do the same layers matter once other layers have been narrowed?**"


def regional_table(fit):
    rows = []
    for key, costs in fit["costs"].items():
        for region, values in zip(
            study.regions(), zip(*costs, strict=True), strict=True
        ):
            rows.append(
                row(key, f"{min(region)}–{max(region)}", *(f"{v:.5f}" for v in values))
            )
    return [
        START
        + " [Switch five equal regions and layer 25](ACTIVATIONS.md#which-groups-of-layers-matter-when-other-groups-have-already-been-cut) in every combination. A cut keeps 23 groups in each affected layer. Compare with the uncut Wide Joint student. Comparison measures absolute error in the change in YES minus NO scores within 32 pairs. Reasoning and Tools measure average next-token divergence in nats on 24 histories each.",
        "",
        "Isolated measures the cost of each cut on Wide. Joint averages the additional cost of each cut over every possible order, with layer 25 already narrowed. Wide-last repeats that calculation keeping layer 25 intact. The five regional contributions in each average sum to the change in loss from narrowing all five regions.",
        "",
        "| Rule | Layers | Comparison | Reasoning | Tools |",
        "|---|---|---:|---:|---:|",
        *rows,
        "",
        "Select using the lowest of the three rank advantages. Show the actual number of groups retained per layer. Within each budget the base and adapter parameter counts match. Reuse the region selection at the smaller budget without refitting.",
        "",
        "| Mean | Assignment | 0–4 | 5–9 | 10–14 | 15–19 | 20–24 | 25 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
        *(
            row(budget, key, *study.widths(budget, fit["rules"][key])[::5])
            for budget, key in product(study.BUDGETS, study.RULES)
        ),
        "",
    ]


def combinations(train):
    rows = []
    masks = (*study.regions(), (25,))
    ref = study.source.measure(train["observations"][0][:64])
    for i, (loss, obs) in enumerate(
        zip(train["loss"], train["observations"][:64], strict=True)
    ):
        active = [
            str(min(g)) + "–" + str(max(g)) if len(g) > 1 else "25"
            for j, g in enumerate(masks)
            if i & (1 << j)
        ]
        details = study.source.measure(obs[:64])
        kept = len(set(ref["pairs"]) & set(details["pairs"]))
        rows.append(
            row(
                ", ".join(active) or "none",
                details["right"],
                len(details["pairs"]),
                kept,
                details["flips"],
                *(f"{value:.5f}" for value in loss),
            )
        )
    return [
        "**All combinations on the fitting histories.** Identify each intervention by the layers narrowed. The comparison counts use the winning token among all possible tokens. Kept counts Wide’s successful pairs. Flips counts changed verdicts on irrelevant values. The final three columns are the losses used to select the assignment.",
        "",
        "| Layers narrowed | Correct /64 | Pairs /32 | Kept | Flips /32 | Comparison | Reasoning | Tools |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not study.marker(study.FIT).is_file():
        return []
    train = study.checked(study.FIT)
    out = [*regional_table(train), *combinations(train)]
    panels, guards = [], []
    times = [row(study.FIT, 112, 68, f"{train['seconds']:.2f}")]
    for stage in study.STAGES[1:]:
        if not study.marker(stage).is_file():
            continue
        data = study.checked(stage)
        values = data["metrics"]
        times.append(row(stage, 96, len(values), f"{data['seconds']:.2f}"))
        ref = values[0]
        if stage != study.GUARD:
            panels.append(row(stage, "wide", "uncut", *prior.counts(ref, ref, ref)))
        for j, (budget, key) in enumerate(product(study.BUDGETS, study.RULES), 1):
            if stage == study.GUARD:
                reason, tools, *div = values[j]
                guards.append(
                    row(budget, key, reason, tools, *(f"{v:.5f}" for v in div))
                )
            else:
                if key == study.EVEN:
                    old = values[j]
                panels.append(
                    row(stage, budget, key, *prior.counts(values[j], ref, old))
                )
    if panels:
        out.extend(
            [
                "Count both first verdicts correct on a relevant change. Kept and Missed refer to pairs solved by Wide. Gained and Lost compare with Uniform. Flips counts changes of verdict on irrelevant values. Other counts openings besides YES and NO. Score averages the worse signed margin under each change of unrelated value.",
                "",
                "| Panel | Mean | Rule | Right /96 | Pairs /48 | Kept | Missed | Gained | Lost | Flips /48 | Other | Score | KL |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *panels,
                "",
            ]
        )
    if guards:
        out.extend(
            [
                "Compare the winning token with Wide on 48 reasoning and 48 tool histories. The three reasoning stages each have 16 histories. Report mean divergence separately for each stage and for tools.",
                "",
                "| Mean | Rule | Reasoning same | Tool same | Entry KL | Middle KL | End KL | Tool KL |",
                "|---:|---|---:|---:|---:|---:|---:|---:|",
                *guards,
                "",
            ]
        )
    return [
        *out,
        "Each timing includes three repeated masks and the final restoration. All interventions here are temporary. File costs and complete generation require physical tests.",
        "",
        "| Panel | Histories | Passes | Seconds |",
        "|---|---:|---:|---:|",
        *times,
        "",
    ]
