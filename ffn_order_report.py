"""Report only aggregate checks for the linked feed-forward permutations."""

from statistics import mean

import ffn_order as o
from followups import row


def effects(layers):
    shifts = [
        [100 * (s["after"][j] / s["prior"][j] - 1) for s in layers] for j in (0, 1)
    ]
    return (
        max(s["relative"] for s in layers),
        *(mean(diff) for diff in shifts),
        sum(x < -1e-7 for x in shifts[1]),
    )


def percent(value):
    return f"{value:+.2f}%" if abs(value) >= 0.005 else "0.00%"


def report():
    rows = []
    for arm, title in o.ARMS.items():
        if not o.path(arm).with_suffix(".json").is_file():
            continue
        data = o.checked(arm)
        error, plain, weighted, lower = effects(data["layers"])
        rows.append(
            row(
                title,
                f"{data['bytes']:,}",
                f"{error:.2e}",
                percent(plain),
                percent(weighted),
                lower,
            )
        )
    if not rows:
        return []
    return [
        "### Does sorting feed-forward weights help?",
        "",
        "Each of the 26 layers has 9,216 intermediate channels. We moved the matching gate and up rows, down columns and calibration entries together. Every inverse permutation restored the source weights. We reproduced every original Q2 down projection byte for byte before testing a new order. See the [ordering protocol](ACTIVATIONS.md#can-sorting-change-what-survives-quantization).",
        "",
        "Output error is the largest relative difference on two test vectors per layer before quantization, computed in double precision. The next columns average the per-layer changes in down-projection mean squared weight error versus aligned Q2. The second measure weights each channel by its observed mean squared activation. Lower counts layers where this weighted error fell. It ignores correlations between channels and cannot tell us how many answers survive.",
        "",
        "| Ordering | Bytes | Output error | Weight error Δ | Activity-weighted Δ | Lower /26 |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Activation energy groups the most active units. Weight profiles groups columns with similar magnitudes across 32 output bands. Dispersed energy distributes activation ranks across 16-channel groups and was added after inspecting early layer errors. The controls shuffle individual units or move intact groups of 256. The latter must preserve quantized down weights exactly after undoing the shuffle.",
        "",
        "All files retain the same 3.43B parameters and the same storage cost as aligned Q2. Compare completed answers, losses and gains at that size in the [single-user tests](#do-precision-choices-survive-a-single-user-export).",
        "",
    ]
