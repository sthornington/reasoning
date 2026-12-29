"""Aggregate paired opening counts for the signed intervention and export."""

from statistics import fmean

import rule_card_contrast as e
from followups import row


def counts(before, after):
    base = e.hits(before)
    current = e.hits(after)
    db = set(range(0, 48, 2))
    web = set(range(1, 48, 2))
    return [
        len(current & db),
        len((current - base) & db),
        len((base - current) & db),
        len(current & web),
        len((current - base) & web),
        len((base - current) & web),
        len(e.complete(after)),
        f"{fmean(x[1] for x in after):+.3f}",
    ]


def retained(panels):
    good = [e.complete(panels[k]) for k in e.PANELS]
    return [*map(len, good), len(set.intersection(*good))]


def report():
    if not e.DONE.is_file():
        return []
    study = e.records()
    base = study["before"]
    first = base["Rank"]
    sites = [row("Original", "–", "–", *counts(first, first))]
    for key in sorted(study["screen"], key=int):
        obs = study["screen"][key]
        sites.append(
            row(
                key,
                f"{obs['predicted']:.3f}",
                f"{obs['norm']:.4f}",
                *counts(first, obs["rows"]),
            )
        )
    cells = []
    shared = [row("Original", "–", *retained(base))]
    for k in e.PANELS:
        cells.append(row(k, "Original", "–", *counts(base[k], base[k])))
    for arm in e.ARMS:
        v = study["files"][arm]
        for task in ("activation", "weight"):
            shared.append(row(arm, task, *retained(v[task])))
            for k in e.PANELS:
                cells.append(row(k, arm, task, *counts(base[k], v[task][k])))
    size = study["files"][e.ARMS[0]]
    return [
        "### Which layer preserved the opening database calls?",
        "",
        f"The [signed projection](ACTIVATIONS.md#where-can-one-rank-distinguish-a-missing-card-from-a-supplied-card) used Half High. We fitted 60 signed changes and 380 protected positions using the first wording, then selected layer {study['selected']} using the second wording of the same six training topics. Layer 25 was reserved as the fixed comparison. The estimate gives the projected tool margin change in logits for one unit of the fitted response. Norm gives the Frobenius norm of the added matrix.",
        "",
        "DB and Web count correct opening tokens for each tool out of 24. Gains and losses compare the same cases with Half High. Four requires all four combinations of card and measurement on one decision, out of twelve. Margin averages the score for the required token minus the strongest alternative in the full vocabulary.",
        "",
        "| Layer | Estimate | Norm | DB | DB gains | DB losses | Web | Web gains | Web losses | Four | Margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *sites,
        "",
        "The next rows use the other six topics. Each column counts complete four-display decisions. All requires the same decision to pass in every wording, or sixteen correct opening choices. Site uses the selected projection, Reverse flips its sign and Last uses the fit at the last projection. Activation changes the decision position alone. Weight applies the exported edit at all positions.",
        "",
        "| File | Intervention | Check | Reworded | Third | Fourth | All |",
        "|---|---|---:|---:|---:|---:|---:|",
        *shared,
        "",
        "| Wording | File | Intervention | DB | DB gains | DB losses | Web | Web gains | Web losses | Four | Margin |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cells,
        "",
        f"Each deployment has {size['parameters']:,} parameters and occupies {size['bytes']:,} bytes including its adapter. Each reloaded file matched the in-memory weight edit on all 192 reserved openings. Removing it restored the baseline. Completed actions and verdicts require a separate test.",
        "",
    ]
