"""Compare matched questions first, then the same questions with histories fixed."""

from collections import defaultdict
from statistics import fmean, median

import dense_rule_align as m
import dense_rule_fork_report as r
from followups import row

f = m.f
TITLE = "### Do the same layers respond when we hold the entire prefix fixed?"


def subtract(left, right):
    return [x - y for x, y in zip(left, right, strict=True)]


def contrast(records, pairs, sites):
    a, b = sites
    left, hits, _ = r.effect(records, pairs, a)
    right, quiet, _ = r.effect(records, pairs, b)
    delta = subtract(left, right)
    return delta, [a // 2, b // 2, hits, quiet, *r.interval(delta)]


def distances(wide, target, pairs):
    # Compare within-file causal shifts, not raw logits or tensor coordinates.
    groups = defaultdict(list)
    for i in pairs:
        for j in (i, i + 1):
            a, b = wide[j], target[j]
            if a[1:3] != b[1:3] or a[1] < 0:
                raise ValueError("Unequal work positions")

            def effect(rec, layer):
                obs = rec[3]
                return obs[3 + 2 * (2 * layer + 1)][1] - obs[0][1]

            groups[i // 4].append(
                fmean(abs(effect(a, k) - effect(b, k)) for k in range(26))
            )
    return [fmean(part) for part in groups.values()]


def matched(source, target, selected, groups):
    a, b = (r.population(d, groups)[-1] for d in (source, target))
    overlap = sorted(set(a) & set(b))
    if not overlap:
        return [], []
    positions = [
        len(overlap),
        len({i // 4 for i in overlap}),
        *(median(d[j][1] for j in overlap) for d in (source, target)),
        sum(source[j][1] == target[j][1] for j in overlap),
    ]
    rows = []
    for name, sites in selected.items():
        left, own = contrast(source, overlap, sites)
        right, other = contrast(target, overlap, sites)
        rows.append(
            [
                name,
                2 * len(overlap),
                *own,
                *other[2:],
                *r.interval(subtract(left, right)),
            ]
        )
    return positions, rows


def fixed(history, files, selected, groups):
    eligible = r.population(files[history], groups)[-1]
    if not eligible:
        raise ValueError("No check pairs in source")
    table, diff, errors = [], [], {}
    for arm, records in files.items():
        clean = sum(all(records[j][3][0][0] == 0 for j in (i, i + 1)) for i in eligible)
        for name, sites in selected.items():
            _, obs = contrast(records, eligible, sites)
            table.append([history, arm, name, len(eligible), clean, *obs])
        if arm in m.pack.rank.ARMS:
            errors[arm] = distances(files[m.r.DUAL], records, eligible)
    for arm, values in errors.items():
        delta = subtract(values, errors[m.pack.rank.STRONG])
        diff.append(
            [
                history,
                arm,
                len(values),
                f"{fmean(values):.4f}",
                *(r.interval(delta) if arm != m.pack.rank.STRONG else ("–", "–")),
            ]
        )
    return table, diff


def report():
    if not all(f.marker(f.SITE, k).exists() for k in m.HISTORIES):
        return []
    panel = f.g.study()
    source, local = [f.checked(f.SITE, k, panel) for k in m.HISTORIES]
    discovery, groups = r.split(panel[0])
    selected = defaultdict(list)
    for label, _, layer, _ in r.select(source, r.population(source, discovery)[-1]):
        selected[label].append(layer)
    positions, rows = matched(source, local, selected, groups)
    lines = [
        TITLE,
        "",
        "The [matched-history protocol](ACTIVATIONS.md#do-narrower-weights-preserve-the-same-response-on-identical-histories) starts with a retrospective comparison restricted to check pairs reproducible in both files. Common is Self with the fixed start. Local chooses its own start. The first table describes where the files first changed work after the one-word change. Equal means the same number of prior tokens. Their content may still differ.",
        "",
    ]
    if positions:
        lines += [
            "| Shared pairs | Groups | Median prior Common | Median prior Local | Equal position |",
            "|---:|---:|---:|---:|---:|",
            row(*positions),
            "",
            "Both files use the same layer choices from Common. Hits count opposite next tokens after exchanging the branch, quiet hits count the corresponding control. Contrast is the difference between the two signed logit shifts. The final column pair subtracts Local’s contrast from Common’s within each group. All intervals use 2,000 group resamples. The two files still generate different histories.",
            "",
            "| Branch | Directions | Layer | Quiet | Common hits | Quiet hits | Common contrast | 95% interval | Local hits | Quiet hits | Local contrast | 95% interval | Difference | 95% interval |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(row(*values) for values in rows),
            "",
        ]
    tables, errors = [], []
    for history in m.HISTORIES:
        if m.marker(history).exists():
            main, delta = fixed(history, m.checked(history, panel), selected, groups)
            tables.extend(row(*x) for x in main)
            errors.extend(row(*x) for x in delta)
    if not tables:
        return lines + [
            "The same-prefix interventions on reloaded files are pending.",
            "",
        ]
    return lines + [
        "Each source supplies the very same work up to the first difference to all receiving files. Both native choices counts pairs where the receiver already picks both source tokens. Hits count directions choosing the opposite source token after exchange, including any already choosing it beforehand. Every receiver uses the entire source-eligible check set for its contrast.",
        "",
        "| Source | Receiver | Branch | Pairs | Both native choices | Layer | Quiet | Hits | Quiet hits | Contrast | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *tables,
        "",
        "Error is the absolute change relative to wide Dual in the signed effect of a single feed-forward exchange, averaged over the 26 layers and then within each group. A positive difference means the named file departs more from Dual than Contrast does. These measurements use source histories and give no credit for independent decisions.",
        "",
        "| Source | File | Groups | Error | Error minus Contrast | 95% interval |",
        "|---|---|---:|---:|---:|---:|",
        *errors,
        "",
    ]
