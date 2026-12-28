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
    for split, conditions in data["probes"].items():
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
    ]
