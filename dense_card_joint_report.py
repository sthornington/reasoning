"""Compare simultaneous interventions with predictions and actual physical cuts."""

from statistics import fmean

import dense_card_joint as j
from followups import row

d, u, r = j.d, j.u, j.d.r
TITLE = "### Do the joint repairs behave like the individual changes?"


def compare(inputs, pairs, edits, files, effects):
    measured = []
    physical = {}
    rows = []
    metrics = []
    for arm in j.ORDER:
        a, b = edits[arm], files[arm]
        diff = sum(x[0] != y[0] for x, y in zip(a, b, strict=True))
        for name, records in (("gate", a), ("file", b)):
            signals, correct, complete = r.signals(inputs, records)
            values = d.scores(inputs, records)
            gap, midpoint, cost = map(fmean, zip(*values, strict=True))
            if abs(cost - fmean(signals)) > 1e-9:
                raise ValueError("Inconsistent action loss")
            metrics.append(
                row(
                    arm,
                    name,
                    f"{gap:.4f}",
                    f"{midpoint:+.4f}",
                    f"{cost:.4f}",
                    correct,
                    complete,
                    diff if name == "file" else "–",
                )
            )
            if name == "file":
                physical[arm] = values
    baseline = d.scores(inputs, edits[u.C])
    for name in u.ARMS:
        first, second = pairs[name]
        predicted = [
            a[0] + b[0] for a, b in zip(effects[first], effects[second], strict=True)
        ]
        gated = [k[0] for k in d.delta(d.scores(inputs, edits[name]), baseline)]
        real = [k[0] for k in d.delta(physical[name], physical[u.C])]
        interaction = [a - b for a, b in zip(gated, predicted, strict=True)]
        residual = [a - b for a, b in zip(real, gated, strict=True)]
        rows.append(
            row(
                name,
                f"{fmean(predicted):+.4f}",
                f"{fmean(gated):+.4f}",
                *r.interval(interaction),
                f"{fmean(real):+.4f}",
                *r.interval(residual),
            )
        )
    for name in (u.LOW, u.DAMAGE, u.UNION):
        paired = d.delta(physical[u.HEAL], physical[name])
        measured.append(
            row(
                name,
                *r.interval([z[0] for z in paired]),
                *r.interval([z[2] for z in paired]),
            )
        )
    return [
        "Use the same 12 check exhibits throughout. Compare the [simultaneous restorations](ACTIVATIONS.md#do-two-individual-repairs-add-up-in-an-exported-file) against Contrast in the corresponding implementation. Add the two individual recoveries in name sensitivity to obtain the prediction. Interaction subtracts that prediction from the simultaneous gate result. Residual subtracts the gate improvement from the physical improvement. All intervals resample whole paired exhibits 2,000 times.",
        "",
        "| File | Predicted | Gate | Interaction | 95% interval | Physical | Residual | 95% interval |",
        "|---|---:|---:|---:|---|---:|---:|---|",
        *rows,
        "",
        "Physical Restore minus each other physical file. Positive sensitivity and negative loss differences favor Restore.",
        "",
        "| Comparison | Sensitivity difference | 95% interval | Loss difference | 95% interval |",
        "|---|---:|---|---:|---|",
        *measured,
        "",
        "The midpoint measures the preference for FACT averaged over matching and wrong names. Each quartet contains the missing card, two distractors and the matching card. A quartet counts only if all first tokens are correct. Changed compares first choices between each real file and its simulation.",
        "",
        "| File | Execution | Sensitivity | Midpoint | Loss | Correct /96 | Quartets /24 | Changed /96 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *metrics,
        "",
    ]


def report():
    if not j.TEST.exists():
        return []
    pairs, edits, files = j.checked()
    values = d.checked(True)[2][d.REPAIR]

    def check(rows):
        return {k: v[d.N :] for k, v in rows.items()}

    return [
        TITLE,
        "",
        *compare(d.inputs()[d.N :], pairs, check(edits), check(files), values),
    ]
