"""Evaluate which individual query transfers survive true same-side counterfactuals."""

from statistics import fmean

import dense_source_apply as experiment
from followups import row

tap, data, pick = experiment.tap, experiment.data, experiment.pick
START = "**Can a single query recover the reading selected by the card?**"
SPLITS = ("discovery", "replication")
KINDS = ("same", "conflict", "equal")


def measure(entry, amounts, which):
    top, *scores = entry
    cutoff = amounts[0]
    value, other = amounts[which], amounts[3 - which]
    if value == other:
        other = 2 * cutoff - value
    if len({cutoff % 10, value % 10, other % 10}) != 3 or len(scores) != 10:
        raise ValueError("Ambiguous candidate digits")
    return (
        int(top == 1048 + value % 10),
        int(top == 1048 + cutoff % 10),
        scores[value % 10] - scores[other % 10],
        scores[value % 10] - scores[cutoff % 10],
    )


def outcomes(histories, rows):
    if len(histories) != data.N:
        raise ValueError("Incomplete panel")
    return [measure(r, x[5], x[4]) for x, r in zip(histories, rows, strict=True)]


def group(histories, part, kind):
    n = 128 if kind == "same" else 32
    ids = [
        i
        for i, (j, label, *_) in enumerate(histories)
        if (j // 8) == part and label == kind
    ]
    if len(ids) != n:
        raise ValueError("Wrong comparison group")
    return ids


def describe(scores, ids):
    good = {i for i in ids if scores[i][0]}
    return [
        len(good),
        sum(scores[i][1] for i in ids),
        sum(i ^ 2 in good for i in good if not i & 2),
        *(f"{fmean(scores[i][j] for i in ids):.4f}" for j in (2, 3)),
    ]


def contrast(a, b, ids, col):
    diffs = {i: a[i][col] - b[i][col] for i in ids}
    by_station = [
        fmean(v for i, v in diffs.items() if i // 24 == s)
        for s in sorted({i // 24 for i in ids})
    ]
    return [
        sum(v > 0 for v in diffs.values()),
        sum(v < 0 for v in diffs.values()),
        sum(v > 0 for v in by_station),
        sum(v < 0 for v in by_station),
    ]


def decision(current, control, base, ids):
    wins, losses, up, down = contrast(current, control, ids, 2)
    gain = sum(current[i][0] - base[i][0] for i in ids)
    return wins > losses and up > down and gain > 0


def robustness(scores, ids):
    good = {i for i in ids if scores[i][0]}
    groups = [j for j in range(0, data.N, 24) if j in ids]
    return [
        sum(j ^ 1 in good for j in good if not j & 1),
        sum(j ^ 4 in good for j in good if not j & 4),
        sum((j // 24 * 24 + ((j % 24) ^ 8)) in good for j in good if j % 24 < 8),
        sum(set(range(j, j + 16)) <= good for j in groups),
    ]


def records(index, histories):
    scores = experiment.checked(index)
    return {
        name: outcomes(histories, scores[j::5])
        for j, name in enumerate(experiment.RULES)
    }


def eligible(results, inputs):
    return all(
        decision(
            results["query"],
            results["wrong query"],
            results["unchanged"],
            group(inputs, j, "same"),
        )
        for j in range(2)
    )


def report():
    if not all(tap.marker(k).is_file() for k in tap.FILES):
        return []
    inputs = data.checked()
    stats, tests, selection, controls = [], [], [], []

    def include(label, values):
        for part, split in enumerate(SPLITS):
            for kind in KINDS:
                ids = group(inputs, part, kind)
                stats.append(row(label, split, kind, len(ids), *describe(values, ids)))
                if kind == "same":
                    controls.append(row(label, split, *robustness(values, ids)))

    for k in tap.FILES:
        include(k, outcomes(inputs, tap.checked(k)["rows"]))
    if pick.DONE.exists():
        for i, (layer, head, *weights) in enumerate(pick.checked()):
            passed = "pending"
            if experiment.marker(i).exists():
                results = records(i, inputs)
                passed = "yes" if eligible(results, inputs) else "no"
                for name in experiment.RULES[1:]:
                    include(f"{layer}/{head} {name}", results[name])
                for part, split in enumerate(SPLITS):
                    for name in ("query", "output"):
                        for kind in KINDS:
                            ids = group(inputs, part, kind)
                            current = results[name]
                            for other in ("unchanged", "wrong " + name):
                                baseline = results[other]
                                tests.append(
                                    row(
                                        f"{layer}/{head}",
                                        split,
                                        kind,
                                        name,
                                        other,
                                        sum(
                                            current[j][0] and not baseline[j][0]
                                            for j in ids
                                        ),
                                        sum(
                                            baseline[j][0] and not current[j][0]
                                            for j in ids
                                        ),
                                        *contrast(current, baseline, ids, 2),
                                        *contrast(current, baseline, ids, 3),
                                    )
                                )
            selection.append(row(layer, head, *(f"{v:.6f}" for v in weights), passed))
    lines = [
        START
        + " [Test each query and mixed head output separately](ACTIVATIONS.md#can-changing-one-query-recover-the-missing-reading). The model receives a fixed prefix up to the last digit with both possible verdicts. Same uses two distinct readings on the same side of both cutoffs. Conflict and Equal use earlier prompts. Half of each panel is for discovery. The other half checks different stations. The scores are local to this digit.",
        "",
    ]
    if selection:
        lines.extend(
            [
                "The site ranking uses just the three digit keys in Peak. Match uses Wide's query. Reversed uses Wide's query on the opposite card. The heuristic is separate from the subsequent intervention. Pass requires a query effect on both splits of the new questions. Layer and head indices start at zero.",
                "",
                "| Layer | Head | Ranking | Match | Peak | Reversed | Pass |",
                "|---:|---:|---:|---:|---:|---:|---|",
                *selection,
                "",
            ]
        )
    lines.extend(
        [
            "Correct and Cutoff count the winning digit across the full vocabulary. Both requires the correct digit for both card months. Reading and Cutoff gap are mean differences of the relevant logit from the other reading and the cutoff. For equal readings the first comparison uses the opposite offset from the cutoff.",
            "",
            "| File or intervention | Split | Panel | N | Correct | Cutoff | Both | Reading | Cutoff gap |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *stats,
            "",
            "Pairs on the same-side panel require two correct digits when only the opening verdict, cutoff or report order changes. All requires an entire group of sixteen correct digits.",
            "",
            "| File or intervention | Split | Verdict /64 | Cutoff /64 | Order /64 | All /8 |",
            "|---|---|---:|---:|---:|---:|",
            *controls,
            "",
        ]
    )
    if tests:
        lines.extend(
            [
                "Gained and Lost compare correct predictions with the reference intervention on the same histories. For each margin, Up and Down count individual increases and decreases. Better and Worse count station means across eight stations. Ties contribute to neither. Wrong means the donor alone receives the opposite card month.",
                "",
                "| Site | Split | Panel | Patch | Reference | Gained | Lost | Reading up | Down | Better | Worse | Cutoff up | Down | Better | Worse |",
                "|---|---|---|---|---|" + "---:|" * 10,
                *tests,
                "",
            ]
        )
    return lines
