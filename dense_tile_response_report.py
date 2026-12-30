"""Summarize the interventions that cross native network inputs and weights."""

from statistics import mean

import dense_tile_response as r
from followups import row

PAIR = r.b.m.PAIR
DIRECT, COMPACT, INPUT, SHIFT, JOINT, TOTAL = r.ORDER


def check(rows, key):
    if set(rows) != set(r.i.SMALL):
        return []
    if key not in (DIRECT, COMPACT):
        raise ValueError("Not a weight comparison")
    label = "Wider" if key == DIRECT else "Each compact file"
    trials = []
    for k, layers in rows.items():
        if k != PAIR:
            delta = [
                x[key][1] - y[key][1] for x, y in zip(rows[PAIR], layers, strict=True)
            ]
            wins = sum(z < 0 for z in delta)
            avg = mean(delta)
            trials.append(
                row(
                    label,
                    k,
                    wins,
                    f"{avg:+.7f}",
                    "Pass" if avg < 0 and wins >= 14 else "Fail",
                )
            )
    return trials


def summary(data):
    return [mean(z[key][1] for z in data) for key in r.ORDER]


def report():
    rows = {k: r.checked(k) for k in r.i.SMALL if r.marker(k).exists()}
    if not rows:
        return []
    summary_rows = []
    details = []
    for k, layers in rows.items():
        values = summary(layers)
        fewer = sum(z[TOTAL][1] < z[INPUT][1] for z in layers)
        summary_rows.append(row(k, *(f"{x:.6f}" for x in values), fewer))
        for j, z in enumerate(layers):
            diff = z[TOTAL][1] - z[INPUT][1]
            details.append(
                row(k, j, *(f"{z[key][1]:.6f}" for key in r.ORDER), f"{diff:+.6f}")
            )
    lines = [
        "### How much did the inputs and the weights each change the computation?",
        "",
        "The [native input exchanges](ACTIVATIONS.md#does-each-branch-still-help-on-the-actual-inputs-from-the-compact-model) replay 256 prompts with no adapter. At every layer we measure the feed-forward output at the last prompt position for each combination of the wider and compact weights with the wider and compact inputs. We read back every injected state, rerun four interventions per launch and reproduce four original trajectories after disabling the intervention.",
        "",
        "Each cell measures the squared error in matched changes relative to the wider branch's response on its own inputs. We average over four prompt types and then layers. Weight W and Weight C change only the weights, holding the input fixed to that of the wider or compact file. Input W and Input C change only the input with the indicated weights held fixed. Interaction measures the squared change in the weight effect across the two input sources. Total changes both together. These squared quantities do not add. Closer counts layers where the compact weights on compact inputs reduced the distance to the original response compared with using wider weights on those same compact inputs.",
        "",
        "| File | Weight W | Weight C | Input W | Input C | Interaction | Total | Closer /26 |",
        "|---|" + "---:|" * 7,
        *summary_rows,
        "",
    ]
    trials = check(rows, DIRECT) + check(rows, COMPACT)
    if trials:
        lines.extend(
            [
                "Pair must have a lower mean error from changing weights and win at least 14 layers against each control. When comparing on compact inputs each ranking supplies its own states. The interventions share inputs within each comparison of two sets of weights. They do not share them across all four rankings in this second test.",
                "",
                "| Input source | Comparison | Pair lower /26 | Pair minus comparison | Result |",
                "|---|---|---:|---:|---|",
                *trials,
                "",
            ]
        )
    lines.extend(
        [
            "### At which layers did a change of input matter more than a change of weights?",
            "",
            "The prediction for Pair and Shift is that Input W exceeds Weight W in both layers 24 and 25. Net is Total minus Input W. A negative value means that switching to compact weights partly corrected an input error at that site.",
            "",
            "| File | Layer | Weight W | Weight C | Input W | Input C | Interaction | Total | Net |",
            "|---|" + "---:|" * 8,
            *details,
            "",
        ]
    )
    return lines
