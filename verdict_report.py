"""Track decisions conditional on both retrieval trajectories and activation swaps."""

import random
from collections import Counter
from statistics import mean

import verdict_map as v

p, e = v.p, v.e


def outcomes(rows):
    valid = {}
    for q, row in zip(p.lookup.panel(), rows, strict=True):
        if q["uid"] != row["uid"]:
            raise ValueError("Different task")
        if q["need"] == "read":
            continue
        expected = [[k, e.keys(q)[k]] for k in e.NEEDS[q["need"]]]
        trajectory = row["actions"]
        if [a[:2] for a in trajectory[:-1]] != expected:
            continue
        kind, arg, _ = trajectory[-1]
        valid[q["name"], q["condition"], q["above"]] = (
            arg.split()[0] if kind == "answer" else None
        )
    grouped = Counter()
    for (name, condition, above), a in valid.items():
        other = (name, condition, False)
        if above and other in valid:
            b = valid[other]
            grouped[
                "invalid" if a is None or b is None else a if a == b else "switch"
            ] += 1
    return [
        sum(grouped.values()),
        *(grouped[k] for k in ("YES", "NO", "invalid", "switch")),
    ]


def interval(values):
    rng = random.Random(v.SEED)
    scores = sorted(mean(rng.choices(values, k=len(values))) for _ in range(1000))
    return f"{scores[24]:+.3f} to {scores[974]:+.3f}"


def report():
    from followups import row

    if not v.DONE.exists():
        return []
    data = v.checked()
    lines = []
    contrasts = []
    for split, conditions in data["probes"].items():
        paired = [
            x - y
            for x, y in zip(
                v.shifts(conditions, "verdict"),
                v.shifts(conditions, "random"),
                strict=True,
            )
        ]
        contrasts.append(
            row(
                split,
                f"{mean(paired):+.3f}",
                interval(paired),
                sum(y > 0 for y in paired),
            )
        )
        for k, values in conditions.items():
            shift = v.shifts(conditions, k)
            lines.append(
                row(
                    split,
                    k,
                    *(f"{mean(q['margin'][i] for q in values):+.3f}" for i in range(2)),
                    f"{mean(shift):+.3f}",
                    interval(shift),
                    sum(x > 0 for x in shift),
                    sum(q["hits"][0] for q in values),
                    sum(q["hits"][0] == 4 for q in values),
                )
            )
    return [
        "## Where does the verdict follow the comparison?",
        "",
        "For each of twelve records cross two thresholds and two opposite directions. Keep both correct sources available after two requests. In the [matched control](ACTIVATIONS.md#where-does-the-verdict-follow-the-comparison) change the direction only in an unrelated ticket check. Measure the interaction in the log odds of YES over NO. A fixed preference for YES cancels. Exchange the last activation of 256 down-projection inputs in every layer between opposite directions. Base makes no exchange. Quiet uses the smallest absolute derivatives.",
        "",
        "Effect is the reduction in relevant interaction less the reduction for the control. The descriptive 95% interval resamples twelve records. Positive counts records with positive effects. The selection panel determined the ranking. Replication changes the year, names and wording. Hits require the winning token across the full vocabulary on relevant questions. Groups require all four. These are one-token interventions.",
        "",
        "| Panel | Exchange | Relevant | Control | Effect | Interval | Positive /12 | Hits /48 | Groups /12 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
        *lines,
        "",
        "Subtract the random exchange from the mapped exchange on the same subjects before resampling. A greater effect means both exchanges perturb the comparison by different amounts. This result is conditional on one random placement.",
        "",
        "| Panel | Difference | Interval | Mapped larger /12 |",
        "|---|---:|---|---:|",
        *contrasts,
        "",
    ]


def learned(records):
    from followups import row

    if not records:
        return []
    baseline = v.checked()["probes"]
    lines = []
    for split in v.SPLITS:
        subjects = baseline[split]["base"]
        models = {
            "Unedited": subjects,
            **{v.c.CROSSED[k]: rec["verdict"][split] for k, rec in records.items()},
        }
        for label, values in models.items():
            margins = [s["margin"][0] - s["margin"][1] for s in values]
            difference = [
                m - s["margin"][0] + s["margin"][1]
                for m, s in zip(margins, subjects, strict=True)
            ]
            lines.append(
                row(
                    split,
                    label,
                    f"{mean(margins):+.3f}",
                    f"{mean(difference):+.3f}",
                    interval(difference),
                    sum(s["preferred"][0] == 4 for s in values),
                    sum(s["hits"][0] for s in values),
                    sum(s["hits"][0] == 4 for s in values),
                    sum(s["hits"][1] == 4 for s in values),
                )
            )
    return [
        "### Does training the chosen columns change the comparison?",
        "",
        "The [four fits](ACTIVATIONS.md#can-we-repair-the-comparison) use counterfactual thresholds on verified records. Verdict loss gives half the final-answer term to picking the correct verdict. Interaction subtracts the control from the relevant comparison. Change and the paired interval compare the reloaded adapter to the same unedited model. Preferred requires the correct direction within YES and NO for all four variants. Hits and Groups require a first token that outranks the full vocabulary. Control requires the correct verdict on all four questions when the direction changes only in the irrelevant note.",
        "",
        "| Panel | Fit | Interaction | Change | Interval | Preferred /12 | Hits /48 | Groups /12 | Control /12 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
        *lines,
        "",
    ]
