"""Explore single-layer generalization with one task family omitted from selection."""

from statistics import mean

import transfer_exchange as t
from followups import row
from width_study import read

x = t.x


def domains(group="discover"):
    seed, count, _ = x.PANELS[group]
    questions = t.answers.s.fresh(seed)
    return [
        questions[i + k].domain
        for i in range(0, 128, 16)
        for k in range(0, 2 * count, 2)
    ]


def subset(panel, ids):
    def keep(values):
        if len(values) != len(panel["cut"]):
            raise ValueError("Mismatched paired losses")
        return [values[i] for i in ids]

    return {
        "cut": keep(panel["cut"]),
        "energy": keep(panel["energy"]),
        "layers": {i: [keep(a), keep(b)] for i, (a, b) in panel["layers"].items()},
    }


def folds(panel, depth, groups, other=None, repeat=None):
    if (
        len(groups) != len(panel["cut"])
        or len(groups) != 16
        or len(set(groups)) != 4
        or any(groups.count(k) != 4 for k in groups)
    ):
        raise ValueError("Unbalanced task groups")
    for label in dict.fromkeys(groups):
        fit = [i for i, k in enumerate(groups) if k != label]
        if repeat is None:
            held = subset(panel, [i for i, k in enumerate(groups) if k == label])
            plan = t.selections(subset(panel, fit), depth)
            choices = {k: plan[k] for k in ("selected", "quiet", "plain")}
            if other is not None:
                if len(other["layers"]) != depth:
                    raise ValueError("Layer numbers are not comparable")
                choices["borrowed"] = t.selections(subset(other, fit), depth)[
                    "selected"
                ]
        else:
            ids = [i for i, k in enumerate(domains("repeat")) if k == label]
            if len(ids) != 8 or len(repeat["cut"]) != 32:
                raise ValueError("Missing replication comparisons")
            held = subset(repeat, ids)
            plan = t.selections(panel, depth)
            choices = {k: plan[k] for k in ("selected", "quiet")}
        result = {}
        baseline = x.error(held, held["cut"])
        for key, indices in choices.items():
            result[key] = [
                (
                    i,
                    baseline - x.error(held, held["layers"][str(i)][0]),
                    x.score(held, i),
                )
                for i in indices
            ]
        yield label, result


def audit(name, panel, depth, other=None, repeat=None):
    original = t.selections(panel, depth)["selected"]
    trials = list(folds(panel, depth, domains(), other, repeat))
    summary, details = [], []
    for label, result in trials:
        layers, gains, scores = zip(*result["selected"], strict=True)
        details.append(
            row(
                name,
                label,
                ", ".join(map(str, layers)),
                sum(a == b for a, b in zip(layers, original, strict=True)),
                sum(v > 0 for v in gains),
                sum(v > 0 for v in scores),
                f"{mean(gains):+.5f}",
            )
        )
    for arm in trials[0][1]:
        compared = [
            (i, j, gain, gain_other, score)
            for _, result in trials
            for (i, gain, _), (j, gain_other, score) in zip(
                result["selected"], result[arm], strict=True
            )
        ]
        summary.append(
            row(
                name,
                "Other width" if arm == "borrowed" else t.ARMS[arm],
                sum(a == b for a, b, *_ in compared),
                sum(g > 0 for _, _, _, g, _ in compared),
                sum(s > 0 for *_, s in compared),
                f"{mean(g for _, _, _, g, _ in compared):+.5f}",
                sum(a > b for _, _, a, b, _ in compared),
                sum(a < b for _, _, a, b, _ in compared),
            )
        )
    return summary, details


def report():
    panels = {}
    for n in (24, 14):
        if x.marker(n).exists():
            x.checked(x.keys(n)[0])
            panels[n] = read(x.marker(n))["results"]
    inputs = [
        (name, panels[n], 26, panels.get(partner, {}).get("discover"))
        for n, partner, name in ((24, 14, "2.69B"), (14, 24, "2.08B"))
        if n in panels
    ]
    for role, name in t.tr.LABELS.items():
        if t.marker(role).exists():
            inputs.append(
                (
                    name + " BF16",
                    t.checked(role),
                    t.tr.config(role)["layers"],
                    None,
                )
            )
    if not inputs:
        return []
    overview, parts, replication = [], [], []
    for name, data, depth, other in inputs:
        summary, details = audit(name, data["discover"], depth, other)
        overview.extend(summary)
        parts.extend(details)
        fixed, _ = audit(name, data["discover"], depth, repeat=data["repeat"])
        replication.extend(fixed)
    header = [
        "| Target | Choice | Same /16 | Helped /16 | Both /16 | Mean gain | Exchange wins | Exchange losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    return [
        "### Can three skills predict which layers help a fourth?",
        "",
        "This exploratory check reuses the 16 discovery pairs. In each fold we choose one layer per depth range on 12 pairs, excluding one skill at both difficulty levels. We then score each of those four layers **individually** on the four omitted pairs. The four folds overlap in training. Their 16 comparisons are dependent. The joint four-layer edit and generated answers have separate tests.",
        "",
        "Each row describes the indicated choice. Other width copies layer indices chosen on the same 12 pairs in the other cut of the same parent. All measured corrections come from the target model. Same counts choices shared with local exchange selection. Helped counts lower internal error than the cut. Both also requires that exchanging the correction weakens its effect. Mean gain averages the 16 reductions in normalized error. Wins and losses compare local exchange selection against that row on held-out error, leaving ties uncounted.",
        "",
        *header,
        *overview,
        "",
        "For the local exchange choices, unchanged counts how many layer choices agree with the original selection on all 16 pairs. The omitted skill enters that original selection and only serves to describe stability here.",
        "",
        "| Target | Omitted skill | Layers | Unchanged /4 | Helped /4 | Both /4 | Mean gain |",
        "|---|---|---|---:|---:|---:|---:|",
        *parts,
        "",
        "For comparison, the original experiment chose layers once using all four skills on 16 pairs. Here we evaluate each of those fixed layers on the eight new replication pairs for each skill. The 16 comparisons now reuse the same four layers. This checks new questions within familiar skills. It also doubles the number of test pairs per skill.",
        "",
        *header,
        *replication,
        "",
    ]
