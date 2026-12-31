"""Check whether holding SwiGLU fixed resolves unpredictable dose effects."""

import dense_cutoff_clamp as study
from followups import row

direct = study.direct
m = direct.m
START = "**Does holding the last feed-forward response fixed restore the predicted direction?**"


def improves(normal, fixed):
    return sum(fixed[4:6]) > sum(normal[4:6]) and fixed[6] < normal[6]


def changes(scores, baseline, ids):
    gain = sum(scores[i][0] and not baseline[i][0] for i in ids)
    loss = sum(baseline[i][0] and not scores[i][0] for i in ids)
    correct = sum(scores[i][0] for i in ids)
    return (correct, gain, loss)


def contrasts(results):
    return [
        {
            "unchanged": results["unchanged"],
            "zero": results[label + "zero"],
            "double": results[label + "double"],
        }
        for label in ("", "fixed ")
    ]


def report():
    rows = []
    accuracy = []
    for panel in study.prior.LABELS:
        arms = [arm for arm in study.rank.ARMS if study.marker(panel, arm).exists()]
        if not arms:
            continue
        inputs = direct.source(panel).data.checked()
        guesses = direct.checked(panel)
        for arm in arms:
            site = study.rank.checked()[arm][:2]
            name = "/".join(map(str, site))
            scores = {
                k: m.outcomes(inputs, v) for k, v in study.checked(panel, arm).items()
            }
            for part in (0, 1):
                ids = m.group(inputs, part, "same")
                pred = guesses[arm][128 * part : 128 * (part + 1)]
                normal, fixed = [
                    direct.compare(pred, v, ids) for v in contrasts(scores)
                ]
                rows.append(
                    row(
                        panel,
                        name,
                        part + 1,
                        *normal[4:],
                        *fixed[4:],
                        "yes" if improves(normal, fixed) else "no",
                        "yes" if min(fixed[4:6]) >= 96 else "no",
                    )
                )
                for kind in m.KINDS:
                    idx = m.group(inputs, part, kind)
                    baseline = scores["unchanged"]
                    for label in ("zero", "double"):
                        accuracy.append(
                            row(
                                panel,
                                name,
                                part + 1,
                                kind,
                                len(idx),
                                label,
                                sum(baseline[i][0] for i in idx),
                                *changes(scores[label], baseline, idx),
                                *changes(scores["fixed " + label], baseline, idx),
                            )
                        )
    if not rows:
        return []
    return [
        START
        + " [Replay the unmodified last SwiGLU activation](ACTIVATIONS.md#does-the-last-feed-forward-block-change-the-sign) during each intervention. Verify normal logits, the fixed branch and complete restoration. Zero and Double count correct sign predictions out of 128. Same counts histories where both changes moved the margin the same way. Improved requires more sign matches in total and fewer changes in the same direction. Reached requires at least 96 matches at both doses with the branch fixed. Each criterion applies independently to every set.",
        "",
        "| Panel | Site | Set | Zero | Double | Same | Fixed zero | Fixed double | Fixed same | Improved | Reached |",
        "|---|---|" + "---:|" * 7 + "---|---|",
        *rows,
        "",
        "Base is the original correct count. Normal and Fixed score the same dose with and without the normal feed-forward response to the intervention. Gains and losses compare with the original file on the same histories. These fixed scores require the unmodified model’s activations.",
        "",
        "| Panel | Site | Set | Kind | N | Dose | Base | Normal | Gains | Losses | Fixed | Gains | Losses |",
        "|---|---|---|---|---:|---|" + "---:|" * 7,
        *accuracy,
        "",
    ]
