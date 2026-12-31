"""Matched numerical path comparison without exposing prompts or model outputs."""

from collections import defaultdict

import dense_route_path_report as r
import dense_route_precision as s
from dense_channel_report import table
from followups import row

v, t = s.v, s.t
START = "**Does the arithmetic path change how the weak edit propagates?**"
SITES = ("F2", "A3", "F3", "F4", "F6", "F8", "A9", "F9", "F14", "F25", "norm", "scores")


def transitions(meta, old, new):
    items = defaultdict(list)
    for (kind, index, mode, gold), (_, a), (_, b) in zip(meta, old, new, strict=True):
        items[kind, mode].append((index, gold, a, b))
    for (kind, mode), rows in items.items():
        if len({i for i, *_ in rows}) != len(rows):
            raise ValueError("Unpaired comparison")
        for method in (v.JOINT, v.FIT, t.WEAK, t.REVERSE):
            flips = sum(a[method] != b[method] for _, _, a, b in rows)
            if mode == "direct":
                scores = [
                    (a[method] == gold, b[method] == gold) for _, gold, a, b in rows
                ]
                counts = (
                    sum(a for a, b in scores),
                    sum(b for a, b in scores),
                    sum(b and not a for a, b in scores),
                    sum(a and not b for a, b in scores),
                )
            else:
                counts = ("—",) * 4
            yield kind, mode, method, len(rows), flips, *counts


def contrast(meta, old, new):
    for a, b in zip(r.metrics(meta, old), r.metrics(meta, new), strict=True):
        if a[:3] != b[:3]:
            raise ValueError("Different conditions")
        for label in SITES:
            j = t.FINAL.index(label)
            x, y = a[4][j], b[4][j]
            if label == "F2" and x != y:
                raise ValueError("Changed beginning")
            yield (*a[:2], label, x[5], y[5], y[5] / x[5], x[0], y[0], x[10], y[10])


def paired(meta, old, new):
    """Count prompts that benefit under both endings, without pooling energy."""
    for label in ("F8", "F9", "F14", "norm", "scores"):
        index = t.FINAL.index(label)
        groups = defaultdict(lambda: defaultdict(dict))
        for (kind, i, mode, _), (a, _), (b, _) in zip(meta, old, new, strict=True):
            old_full, new_full = a[index][v.FIT][0], b[index][v.FIT][0]
            lhs = b[index][t.WEAK][0] * old_full
            rhs = a[index][t.WEAK][0] * new_full
            pair = groups[kind][i]
            if min(old_full, new_full, rhs) <= 0 or mode in pair:
                raise ValueError("Invalid prompt comparison")
            pair[mode] = lhs / rhs
        for kind, pairs in groups.items():
            if any(set(z) != {"direct", "open"} for z in pairs.values()):
                raise ValueError("Missing paired ending")
            yield (
                kind,
                label,
                len(pairs),
                sum(max(z.values()) < 0.5 for z in pairs.values()),
                sum(min(z.values()) < 0.5 for z in pairs.values()),
                sum(max(z.values()) < 1 for z in pairs.values()),
            )


def paired_table(items):
    return [
        "Exploratory paired check. Form the weak ratio within one history before comparing with the original. Both half counts prompts below half their previous ratio under both endings. Either half counts prompts below half under at least one ending. Both lower requires only a decrease under both endings.",
        "",
        *table("Width/Task/Point/N/Both half/Either half/Both lower", items, 3),
    ]


def report():
    files, curves, choices, pairs = [], [], [], []
    for w in (v.a.NARROW, v.a.WIDE):
        if not s.marker(w).is_file():
            continue
        labels, original, new, seconds = s.checked(w)
        pairs.extend(row(w, *z) for z in paired(labels, original, new))
        passed = 0
        for task, mode, site, *numbers in contrast(labels, original, new):
            if site == "F8" and numbers[2] < 0.5:
                passed += 1
            curves.append(row(w, task, mode, site, *(f"{x:.6g}" for x in numbers)))
        for values in transitions(labels, original, new):
            choices.append(row(w, *values))
        adapter = v.u.files(w, v.u.RESTORE)[1].stat().st_size
        files.append(
            row(
                w,
                len(labels),
                len(v.repeats(len(labels))),
                s.e.parent(w).stat().st_size + adapter,
                s.e.checked(w)["bytes"] + adapter,
                f"{seconds:.2f}",
                passed,
            )
        )
    if not files:
        return []
    return [
        START
        + " [Control](ACTIVATIONS.md#does-changing-the-numerical-representation-change-the-propagation). Store the same decoded values in float32 at layers 3 through 8. Both file sizes include the Joint adapter. The expanded files are diagnostic copies. Seconds include repeats and exclude the pilot. Passed counts the four conditions where the weak ratio after layer 8 fell below half of its original value.",
        "",
        *table(
            "Width/Histories/Repeats/Original bytes/Expanded bytes/Seconds/Passed",
            files,
            1,
        ),
        *paired_table(pairs),
        "Compare each intervention against the same intervention on the original file. Changed counts differences in the first token. Before and after count correct first choices on direct prompts only. Differences in the unedited Joint indicate that changing representation can move decisions on its own.",
        "",
        *table("Width/Task/Ending/Edit/N/Changed/Before/After/Gained/Lost", choices, 4),
        "Weak is the squared displacement from Joint divided by that of the full edit in that representation. Ratio divides expanded Weak by original Weak. Fit is the full edit's relative target error. Full is the mean squared displacement from Joint for the full edit. The two runs start at identical layer 2 measurements. Their later baselines and target states can differ.",
        "",
        *table(
            "Width/Task/Ending/Point/Original weak/Expanded weak/Ratio/Original fit/Expanded fit/Original full/Expanded full",
            curves,
            4,
        ),
    ]
