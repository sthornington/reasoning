"""Separate changing the output space from the cost of losing one direction."""

import dense_start_report as r
import dense_turn as m
from followups import row

d, w = r.d, m.w
TITLE = "### Does changing the last output direction help?"


def fitting(plan):
    header = (
        "The response energy fractions, strongest first, were "
        + ", ".join(f"{x:.3%}" for x in plan["energy"])
        + "."
    )
    return [
        f"{header} Projecting the mean target gradient into the original four directions retained {plan['fraction']:.3%} of its length. The rotated file won on {', '.join(map(str, plan['grid']))} of 96 fitting prompts at half, one, two and four times the estimated update. The frozen multiplier was {plan['scale']:g}.",
        "",
        "| File | Target /96 | Change from Self | New slot norm |",
        "|---|---:|---:|---:|",
        *(
            row(arm, v["hits"], f"{v['change']:.5f}", f"{v['slot']:.5f}")
            for arm in m.ARMS
            for v in [plan["files"][arm]]
        ),
        "",
    ]


def table(records):
    m.verify(records)
    rows = []
    for k, n in w.SPLITS.items():
        for arm in m.ARMS:
            old, new, _, _, changed, shift, vs_drop = records[k][arm]
            rows.append(row(k, arm, n, old, new, changed, vs_drop, f"{shift:+.3f}"))
    return [
        "The reconstructed model reproduced every recorded leading choice and target log odds after rollback. For each new direction, adding it only at the final position reproduced the full intervention on the two logic panels. Adding it only at earlier positions reproduced removal. Both checks follow from the layer position. Changes count differences from Self. Versus removal compares each leading token with the removal control. Shift is the mean change in target log odds from Self.",
        "",
        "| Panel | File | Cases | Target before | Target after | Changes | Versus removal | Shift |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not w.DONE.exists():
        return []
    parts = [
        TITLE,
        "",
        "The [sorting experiment](ACTIVATIONS.md#can-we-reuse-a-weak-adapter-direction-to-initiate-work) identifies the weakest of four directions by activity on 672 fitting histories. Removed silences it. Rotated writes in the mean target gradient direction. Projected uses the component within the old output space, rescaled to the same length. All three have four slots, the original file size and no controller override. The questions have appeared in earlier measurements.",
        "",
    ]
    if not m.PLAN.exists():
        return parts + ["The slot comparison is pending.", ""]
    parts.extend(fitting(m.planned()))
    if not m.DONE.exists():
        return parts + ["Replication is pending.", ""]
    parts.extend(table(m.checked()))
    if not d.first_file(m).exists():
        return parts + ["The native measurements are pending.", ""]
    parts.extend(r.first(d.first_checked(study=m), m))
    for task in d.TASKS:
        parts.extend(r.decisions(task, m))
    return parts
