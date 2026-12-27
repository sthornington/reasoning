"""Aggregate intervention, rollback and paired response checks for sequential corrections."""

from statistics import mean

import drift_fit as d
from followups import row


def successes(margins):
    if len(margins) % 2 or not margins:
        raise ValueError("Incomplete answer pair")
    return {
        i // 2
        for i in range(0, len(margins), 2)
        if margins[i] > 0 and margins[i + 1] > 0
    }


def tables(data):
    interventions = []
    responses = []
    layers = []
    prior = None
    for arm, panel in data.items():
        title = d.ARMS[arm]
        outcomes = panel["decisions"]
        initial = panel["effects"]["initial"]
        shared = (initial, outcomes["reference"], outcomes["initial"])
        if prior is not None and prior != shared:
            raise ValueError("Unmatched refit controls")
        first = prior is None
        prior = shared
        for region, blocks in d.w.BLOCKS.items():
            stats = [panel["layers"][i] for i in blocks]
            layers.append(
                row(
                    title,
                    region.title(),
                    *(f"{mean(v):.5f}" for v in zip(*stats, strict=True)),
                )
            )
        for j in range(2):
            sl = slice(32 * j, 32 * (j + 1))
            for region in ("initial", *d.w.BLOCKS):
                if region == "initial" and not first:
                    continue
                vals = panel["effects"][region][sl]
                gains = []
                for k in (0, 1):
                    diff = [a[k] - b[k] for a, b in zip(initial[sl], vals, strict=True)]
                    gains.append(
                        sum(
                            a + b > 0
                            for a, b in zip(diff[::2], diff[1::2], strict=True)
                        )
                    )
                interventions.append(
                    row(
                        title if region != "initial" else "Starting 1.96B",
                        j + 1,
                        region.title(),
                        *(f"{mean(v):.4f}" for v in zip(*vals, strict=True)),
                        *(gains if region != "initial" else ["–", "–"]),
                    )
                )
            reference = successes(outcomes["reference"][sl])
            base = successes(outcomes["initial"][sl])
            for key, label in (
                ("reference", "3.22B reference"),
                ("initial", "Starting 1.96B"),
                ("all", title),
            ):
                if not first and key != "all":
                    continue
                values = outcomes[key][sl]
                good = successes(values)
                responses.append(
                    row(
                        label,
                        j + 1,
                        sum(v > 0 for v in values),
                        len(good),
                        len(reference - good),
                        len(good - base),
                        len(base - good),
                    )
                )
    return layers, interventions, responses


def report():
    data = {arm: d.validate(arm) for arm in d.ARMS if d.done(arm).exists()}
    if not data:
        return []
    layers, interventions, responses = tables(data)
    return [
        "### Can later layers compensate for earlier compression?",
        "",
        "Start from the 1.96B mixed model. [Refit each output projection in order](ACTIVATIONS.md#can-later-layers-compensate-for-earlier-compression), so the next layer receives the corrected states. Local function uses the original 3.22B feed-forward function on the student’s input. Reference states uses the 3.22B output on its own input. Drift measures how far these two targets differ. Before and After measure distances to the selected target. These are calibration root mean square errors averaged across layers. Scales can differ across layers.",
        "",
        "| Edit | Layers | Drift | Before | After |",
        "|---|---|---:|---:|---:|",
        *layers,
        "",
        "We intervene on groups of layers separately. Early covers layers 0 to 8, Middle 9 to 17 and Late 18 to 25. Each panel contains 16 new pairs. Question and Work give mean total variation from the 3.22B model before and after supplying its working prefix. Smaller values indicate closer predictions. Gains count pairs that moved closer on average relative to the starting 1.96B model. We check the joint intervention against the saved model after reload and verify rollback.",
        "",
        "| Edit | Panel | Layers | Question | Work | Question gains /16 | Work gains /16 |",
        "|---|---:|---|---:|---:|---:|---:|",
        *interventions,
        "",
        "After the same working prefix, score both candidate answers including the end token. A success requires higher probability for the correct string on each side. Ties fail. Missed counts pairs won by the reference but lost by the listed model. Gained and Lost compare to the starting 1.96B model. This forced choice can succeed even if a model would freely generate an invalid answer. Autonomous runs appear separately.",
        "",
        "| Model | Panel | Right /32 | Pairs /16 | Missed | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *responses,
        "",
    ]
