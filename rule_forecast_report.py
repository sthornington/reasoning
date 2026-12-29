"""Predict changes on individual rule pairs and check both signs separately."""

import guidance_report
import rule_forecast as f
from followups import row

ARMS = ("gate-matched", "up-matched", "both-matched", "gate-opposite", "nearby")


def overlaps(before, after, actual, edited):
    predicted_gains = after - before
    predicted_losses = before - after
    if actual is None and edited is None:
        return [len(predicted_gains), "–", "–", len(predicted_losses), "–", "–"]
    gains = edited - actual
    losses = actual - edited
    return [
        len(predicted_gains),
        len(gains),
        len(predicted_gains & gains),
        len(predicted_losses),
        len(losses),
        len(predicted_losses & losses),
    ]


def compare(name, table, left=None, right=None):
    pair = guidance_report.pairs
    before = pair(table["double"])
    actual, edited = (
        (None, None)
        if left is None and right is None
        else (f.g.t.e.pairs(left), f.g.t.e.pairs(right))
    )
    return [
        row(
            name,
            guidance_report.LABELS[k],
            *overlaps(before, pair(table[k]), actual, edited),
        )
        for k in ARMS
    ]


def report(baseline, aligned):
    data = f.g.checked()
    lines = []
    for name in f.f.a.TEST:
        key = name + " extended"
        lines.extend(compare(name, data[name]["extended"], baseline[key], aligned[key]))
    if f.DONE.exists():
        left = right = None
        if f.f.marker("same", 24).exists():
            left, right = [
                f.f.checked(k, 24)["modes"]["10"]["scores"]["extended"]
                for k in ("original", "same")
            ]
        lines.extend(compare("Fifth", f.checked()["extended"], left, right))
    return [
        "### Did the swaps identify the exact pairs that changed?",
        "",
        "The [case-level check](ACTIVATIONS.md#can-gate-swaps-predict-exactly-which-complete-replies-the-edit-will-recover) compares a first-token change in the activation test with the change in complete answers after reloading the packed files. In both experiments, amplification applies to the first answer choice under the extended instruction with no work tokens. Each gain requires a previously unsuccessful pair to pass. A loss reverses that comparison. Overlap counts the same pair changing in the same direction. Each panel contains 72 pairs.",
        "",
        "The first two panels shown are retrospective. The fifth panel records the swap measurements before any free responses. Dashes mean the independent answer test is pending. All predictions are scored offline and kept out of generation.",
        "",
        "| Panel | Swap | Predicted gains | Actual gains | Overlap | Predicted losses | Actual losses | Overlap |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]
