"""Report independent out-of-year outcomes without exporting individual records."""

import season_trial as t
from followups import row

WIDTHS = {24: "2.69B", 19: "2.39B"}


def groups(book):
    return {
        (q["name"], q["condition"], q["above"]): book.TOPICS.index(q["name"]) // 2
        for q in t.panel(book, "first")
    }


def compare_actions(reference, control):
    for label in t.LABELS:
        if (
            reference["trials"]["00"][label]["rows"]
            != control["trials"]["00"][label]["rows"]
        ):
            raise ValueError("Original trajectories did not reproduce across edits")


def comparison(book, teacher, records):
    totals, changes, timing = [], [], []
    pairs = groups(book)
    for label, wording in t.LABELS.items():
        ref = teacher[label]
        totals.append(
            row(
                "120B",
                wording,
                "Teacher",
                len(ref["first"]),
                len(ref["minimal"]),
                len(ref["pairs"]),
                len(ref["minimal"]),
                0,
                len(ref["reading"]),
                len(ref["reading"]),
                0,
            )
        )
    for n, title in WIDTHS.items():
        if (n, "matched") not in records:
            continue
        match, base = records[n, "matched"]
        controls = {"Original": match["00"]}
        for method in t.s.r.METHODS:
            if (n, method) not in records:
                continue
            scores, data = records[n, method]
            compare_actions(base, data)
            if method != "matched":
                controls[method] = scores["10"]
            for mode, name in t.s.MODES.items():
                if method != "matched" and mode != "10":
                    continue
                arm = name if mode != "11" else "Every turn"
                if mode != "00":
                    arm = method.capitalize() + " " + arm.lower()
                for label, wording in t.LABELS.items():
                    m = scores[mode][label]
                    a, r = m["minimal"], m["reading"]
                    ref = teacher[label]
                    b, q = ref["minimal"], ref["reading"]
                    totals.append(
                        row(
                            title,
                            wording,
                            arm,
                            len(m["first"]),
                            len(a),
                            len(m["pairs"]),
                            len(a & b),
                            len(b - a),
                            len(r),
                            len(q & r),
                            len(q - r),
                        )
                    )
                if method == "matched" and mode in ("00", "10"):
                    timing.append(
                        row(
                            title,
                            arm,
                            f"{sum(x['seconds'] for x in data['trials'][mode].values()):.2f}",
                            f"{sum(data['buffers'].values()):,.2f}",
                            data["state"],
                        )
                    )
        for control, baseline in controls.items():
            for label, wording in t.LABELS.items():
                for metric, key in (("Search", "minimal"), ("Read", "reading")):
                    ref = teacher[label][key]
                    new, old = match["10"][label][key], baseline[label][key]
                    delta = t.s.r.vote.slots.transfer.compare_paths(
                        new & ref, old & ref, pairs
                    )
                    changes.append(row(title, wording, control, metric, *delta))
    return totals, changes, timing


def report():
    if not t.marker("teacher").exists():
        return []
    ref = t.checked("teacher")[0]["teacher"]
    records = {
        (n, method): t.checked(f"{n}-{method}")
        for n in WIDTHS
        for method in t.s.r.METHODS
        if t.marker(f"{n}-{method}").exists()
    }
    totals, changes, timing = comparison(t.b.load(), ref, records)
    lines = [
        "### Does the first-turn gain survive a new year of evidence?",
        "",
        "The [transfer test](ACTIVATIONS.md#will-the-two-row-edit-work-on-unseen-records) uses an unseen year of USGS events, twelve new exhibit names, new cards and different thresholds. Each wording covers the same 120 searches and 24 reading controls. Treat the two wordings as repeated measures. The tools, task type and 24-token limit per turn are unchanged. All edits were frozen before scoring.",
        "",
        "A successful search requires the needed sources in order, no extra calls and an exact decision and supporting values. Pairs require both comparison directions. Kept and missed refer to teacher successes within each wording. The matched, pooled and reversed edits use the original evidence contrast, its average and its opposite respectively.",
        "",
        "| Model | Wording | Edit | Start /120 | Search /120 | Pairs /60 | Kept | Missed | Read /24 | Kept | Missed |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
    ]
    if changes:
        lines.extend(
            [
                "These changes compare the matched first turn with the unedited model and other first-turn edits on teacher successes only. The original action records must match across processes. Positive and negative count month pairs. The descriptive 95% interval resamples six pairs, retaining all related comparisons in each pair. This is a small test in a single domain.",
                "",
                "| Model | Wording | Against | Task | Both | Gained | Lost | Net | Positive | Negative | Interval |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *changes,
                "",
                "Generation covers both wordings on the GB10 and includes tokenization and row changes. It excludes loading and MCP calls. CUDA counts reported model, compute and cache buffers. The row state resides on the host.",
                "",
                "| Model | Edit | Seconds | CUDA MiB | Row state bytes |",
                "|---|---|---:|---:|---:|",
                *timing,
                "",
            ]
        )
    return lines
