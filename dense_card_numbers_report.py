"""Aggregate numeric interaction measurements without prompt or action records."""

from collections import Counter
from itertools import combinations
from statistics import fmean

import dense_card_numbers as n
from followups import row

TITLE = "### Which layer pairs restore sensitivity to numerical comparisons?"


def ranks(profiles, index, direction, count):
    per_name = {
        pair: [
            direction * (a[index] + b[index]) / 2
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ]
        for pair, rows in profiles.items()
    }
    if len(per_name) != 66 or not all(len(v) == 12 for v in per_name.values()):
        raise ValueError("Incomplete selection audit")
    return Counter(
        min(
            per_name,
            key=lambda p, subset=subset: (sum(per_name[p][k] for k in subset), p),
        )
        for subset in combinations(range(12), count)
    )


def robustness(profiles):
    rows = []
    for label, index, direction in ((n.WORST, 1, 1), (n.SIGN, 0, -1)):
        for size in (11, 6):
            selected = ranks(profiles, index, direction, size)
            for pair, count in selected.most_common():
                rows.append(row(label, size, selected.total(), *pair, count))
    effects = []
    complete = {p: sum(x[4] for x in vals) for p, vals in profiles.items()}
    for layer in sorted({i for p in profiles for i in p}):
        included = [v for p, v in complete.items() if layer in p]
        excluded = [v for p, v in complete.items() if layer not in p]
        effects.append(
            row(
                layer,
                min(included),
                max(included),
                f"{fmean(included):.2f}",
                f"{fmean(excluded):.2f}",
                included.count(24),
            )
        )
    return [
        "Exploratory stability check. Repeat the original selection on each subset of 11 or six of the 12 fitting names. Keep both numerical changes and all verdicts for a name together. Overlapping subsets reuse the same measurements and do not provide independent replications.",
        "",
        "| Rule | Names | Subsets | First | Second | Times selected |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Of the 66 restorations, {sum(v == 24 for v in complete.values())} solved all 24 fitting quartets. Compare each layer's 11 possible partners with the 55 pairs that omit the layer. These summaries average over other simultaneous restorations. They do not measure a layer in isolation.",
        "",
        "| Layer | Minimum with | Maximum with | Mean with | Mean without | Perfect with /11 |",
        "|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
    ]


def describe(xs, records, variants):
    values = {name: n.metrics(xs, records[key]) for name, key in variants.items()}
    reference = values[n.u.UNION]
    rows = []
    for label, measures in values.items():
        for text, axis in (("magnitude", 0), ("threshold", 1)):
            v = measures[axis::2]
            diffs = n.d.delta(v, reference[axis::2])
            rows.append(
                row(
                    label,
                    text,
                    *(
                        f"{fmean(z):+.4f}"
                        for z in zip(*[x[:3] for x in v], strict=True)
                    ),
                    sum(x[3] for x in v),
                    sum(x[4] for x in v),
                    *n.d.r.interval([x[0] for x in diffs]),
                )
            )
    return [
        "These are check exhibits only. Positive signed contrast favors the correct verdict on average. The bias column measures the average preference for YES. Worst loss averages the largest intended-token loss in each quartet. Changes subtract Union on each exhibit before resampling the 12 exhibits 2,000 times.",
        "",
        "| Placement | Changed quantity | Signed contrast | Worst loss | Bias | Correct /48 | Quartets /12 | Contrast change | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def report():
    if not n.INPUTS.exists():
        return []
    xs = n.inputs()
    lines = [
        TITLE,
        "",
        "The [numerical test](ACTIVATIONS.md#which-restored-layers-make-the-verdict-respond-to-a-changed-number) supplies the full evidence history. Each set of four changes one number and reverses the requested relation. Correct verdicts are balanced. The signed log odds average the YES preference on true statements and its negative on false statements. A constant preference for one answer cancels. Only first tokens are evaluated here.",
        "",
    ]
    if not n.FIT.exists():
        return [
            *lines,
            "The 192 numerical histories are verified. The 66 layer pairs await testing.",
            "",
        ]
    choices, raw = n.checked()
    base = n.d.base_layers()
    pairs = n.candidates(base)
    order = []
    profiles = {}
    for key, pair in pairs.items():
        scores = n.metrics(xs[: n.N], raw[key])
        profiles[tuple(pair)] = scores
        picked = [
            label for label, wide in choices.items() if sorted(base + pair) == wide
        ]
        order.append(
            row(
                *pair,
                f"{fmean(z[0] for z in scores):+.4f}",
                f"{fmean(z[1] for z in scores):.4f}",
                sum(z[4] for z in scores),
                ", ".join(picked) or "–",
            )
        )
    lines.extend(
        [
            "All placements retain Contrast and restore two additional layers. The signed rule maximizes the mean signed contrast on fitting names. Worst minimizes the worst-token loss averaged over quartets. Minimum is the lowest contrast control.",
            "",
            "| First | Second | Fitting contrast | Worst loss | Quartets /24 | Chosen by |",
            "|---:|---:|---:|---:|---:|---|",
            *order,
            "",
            *robustness(profiles),
        ]
    )
    if n.TEST.exists():
        _, data = n.checked(True)
        variants = {n.u.D: 0, n.u.C: n.m.mask(base), **n.selected()}
        lines.extend(
            describe(xs[n.N :], {k: v[n.N :] for k, v in data.items()}, variants)
        )
    return lines
