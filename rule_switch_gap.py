"""Separate the effect of the missing card from the unrelated measurement."""

import itertools
import math
from statistics import fmean

import rule_final_channels as fc
import rule_handoff_files as files
from followups import row

h = files.h


def quads(rows):
    if len(rows) != 48 or not all(math.isfinite(r[0]) for r in rows):
        raise ValueError("Incomplete or invalid tool contrasts")
    return [tuple(r[0] for r in rows[i : i + 4]) for i in range(0, len(rows), 4)]


def contrast(v):
    """Database minus web in missing/present order, first empty then unrelated."""
    a, b, c, d = v
    return a - b, c - d, (c + d - a - b) / 2, min(a, c) - max(b, d)


def means(rows):
    return [fmean(v) for v in zip(*(contrast(r) for r in quads(rows)), strict=True)]


def fit(rows):
    centers = [((a + b) / 2, (c + d) / 2) for a, b, c, d in quads(rows)]
    return tuple(fmean(v) for v in zip(*centers, strict=True))


def correct(v, thresholds):
    # At equal scores the lower vocabulary index (WEB) wins.
    if h.m.c.FACT <= h.m.c.WEB:
        raise ValueError("Changed tie direction")
    a, b, c, d = v
    x, y = thresholds
    return a > x >= b and c > y >= d


def summary(rows, thresholds):
    cases = quads(rows)
    shifts = [contrast(r) for r in cases]
    shared = (fmean(thresholds),) * 2
    return [
        sum(a > 0 and b > 0 for a, b, _, _ in shifts),
        sum(d > 0 for _, _, _, d in shifts),
        *(
            sum(correct(v, limits) for v in cases)
            for limits in ((0, 0), shared, thresholds, thresholds[::-1])
        ),
    ]


def effects(table, cut):
    out = {}
    for j, i in itertools.pairwise(h.boundaries(cut)):

        def values(n, k, table=table):
            return means(table[str(n)][k])

        start = values(i, "Prefix")
        earlier = values(j, "Prefix")
        later = values(j, "Tail")
        end = values(i, "Tail")
        out[i - 1] = [
            (a - b + c - d) / 2
            for a, b, c, d in zip(start, earlier, later, end, strict=True)
        ]
    return out


def panels():
    tab = h.checked()
    edits = fc.checked()
    copies = files.records()
    layouts = {}
    for label, values in tab.items():
        layouts[label] = {
            "During": values["0"]["Tail"],
            "Reduced": values["0"]["Prefix"],
            **{k: v["tests"]["actions"][label] for k, v in copies["files"].items()},
            **{f"Prefix {n}": values[n]["Prefix"] for n in edits if n != "0"},
            **{f"Edit {n}": v["results"][label] for n, v in edits.items()},
        }
    return tab, layouts


def report():
    if not fc.DONE.is_file() or not files.DONE.is_file():
        return []
    tab, data = panels()
    thresholds = {k: fit(rows) for k, rows in data["Select"].items()}
    rows = []
    for label, v in data.items():
        for k, values in v.items():
            boundary = thresholds[k]
            rows.append(
                row(
                    label,
                    k,
                    *(f"{x:+.3f}" for x in means(values)),
                    *summary(values, boundary),
                )
            )
    cut = h.drops(files.r.SOURCE.records())
    shifts = [effects(tab[k], cut) for k in h.PANELS]
    changes = []
    for site in shifts[0]:
        changes.append(
            row(site, *(f"{x:+.3f}" for stage in shifts for x in stage[site]))
        )
    return [
        "### Does the unrelated measurement move the tool decision more than the card?",
        "",
        "This exploratory calculation reuses the [boundary interventions](ACTIVATIONS.md#at-which-depth-can-the-reduced-model-still-use-the-wider-computation) and [final channel exchanges](ACTIVATIONS.md#can-a-different-set-of-final-channels-preserve-both-evidence-conditions). We compare just the two opening tokens for the database and web. The diagnostic assumes a tool is needed. It cannot check other tokens, complete calls or verdicts.",
        "",
        "For each display take the database score minus the web score. Empty and Other measure how much the missing card raises that difference without and with the unrelated measurement. Shift gives the change due to the measurement averaged over the two card states. Gap is the smaller missing-card score minus the larger supplied-card score. All four columns are averages in logits.",
        "",
        "The six counts are out of 12 decisions. Ordered means both card effects are positive. Possible requires a positive Gap, so one cutoff could solve all four displays of that decision, even allowing the best cutoff for each decision separately. Zero is the original two-token comparison. Common fits one shared cutoff per model on Select. Tagged fits separate cutoffs using the known presence of the unrelated measurement. Reversed swaps the two tags. All fitted cutoffs are means of the relevant scores, fixed across the other samples. Reworded uses the Check decisions.",
        "",
        "| Sample | Layout | Empty | Other | Shift | Gap | Ordered | Possible | Zero | Common | Tagged | Reversed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each row below restores one layer to full width in two orders, averaging the change in each quantity above. Positive Gap changes improve separation. The layer effects sum to the difference between the wider and reduced models. They need not persist in other combinations.",
        "",
        "| Layer | Select empty | Other | Shift | Gap | Check empty | Other | Shift | Gap | Reworded empty | Other | Shift | Gap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]
