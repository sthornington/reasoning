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


def response():
    import ffn_response as r

    if not r.MARKER.is_file():
        return []
    trial = r.verified(r.read(r.MARKER))
    data = trial["errors"]["replication"]
    active = [sum(v[j] > 0 for v in data[r.BASE]) for j in range(2)]
    tables = []
    answers = []
    base = trial["measured"][r.BASE]["replication"]
    labels = {
        r.BASE: "Aligned Q2",
        **{k: o.ARMS[k] for k in r.CANDIDATES if k != r.BASE},
        **r.FITS,
    }
    for k, title in labels.items():
        choices = trial["choices"].get(k, [k] * o.N)
        deltas = []
        for j in range(2):
            shifts = [
                100 * (data[arm][i][j] / data[r.BASE][i][j] - 1)
                for i, arm in enumerate(choices)
                if data[r.BASE][i][j] > 0
            ]
            deltas.append(percent(mean(shifts)) if shifts else "–")
        tables.append(row(title, *(choices.count(a) for a in r.CANDIDATES), *deltas))
        if k not in trial["measured"]:
            continue
        new = trial["measured"][k]["replication"]
        pairs = list(zip(base["right"], new["right"], strict=True))
        hits = new["right"]
        answers.append(
            row(
                title,
                f"{new['margin'] - base['margin']:+.4f}",
                f"{new['logp'] - base['logp']:+.4f}",
                sum(hits),
                sum(a and b for a, b in pairs),
                sum(a and not b for a, b in pairs),
                sum(b and not a for a, b in pairs),
                sum(all(hits[i : i + 3]) for i in range(0, len(hits), 3)),
            )
        )
    return [
        "### Can each layer protect the effect of a changed premise?",
        "",
        "We used 12 groups of three prompts to select a channel order in each layer, then measured 60 groups from 20 other families. The first five columns count layers using each order. We compare each Q2 projection with its original BF16 weights at the same input from aligned Q2, immediately before the answer. Change subtracts the mean of each triple to isolate the response to a change in starting letter. Both columns give mean changes in squared output error by layer relative to aligned Q2. Lower is better.",
        "",
        f"Only layers with nonzero starting error contribute to each percentage. There are {active[0]} for output and {active[1]} for change.",
        "",
        "| Policy | Aligned | Energy | Profile | Spread | Random | Output Δ | Change Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *tables,
        "",
        "Changed premise minimizes the error in the response to a change. Absolute output minimizes total error. Shuffled choices moves the first policy’s assignments among layers. For these three policies we tested the joint effect on first-token predictions. Replacing the projections’ outputs and editing their weights in the original channel order produced identical logits. We verified rollback and checked every tensor of each reloaded GGUF. The serving runtime can still give different answers.",
        "",
        "| Policy | Margin Δ | Log P Δ | Right /180 | Kept | Lost | New | Complete /60 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *answers,
        "",
    ]
