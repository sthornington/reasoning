"""Summarize matched evidence and numerical decisions without source identifiers."""

import cutoff_trial as c
from followups import row


def source(k):
    for guide in ("14B", "8B"):
        if k in c.cm.keys(guide):
            return c.cm.SOURCES[guide]
    for n in (24, 14):
        if k in c.refit.keys(n):
            return c.cm.pg.base(n)
    return k


def report():
    results, changes, costs = [], [], []
    for mode, limit in c.g.t.MODE.items():
        if not c.marker("teacher", mode).exists():
            continue
        measured = {
            k: c.checked(k, mode) for k in c.FILES if c.marker(k, mode).exists()
        }
        for k, (stats, cost) in measured.items():
            name = c.g.FILES[k]
            for need in c.NEEDS:
                data = stats[need]
                ref = measured["teacher"][0][need]
                label = "Lookup" if need == "web" else "Reading"
                results.append(
                    row(
                        limit,
                        name,
                        label,
                        *(
                            len(data[z])
                            for z in ("starts", "wins", "pairs", "flips", "all")
                        ),
                        *(
                            len(ref[z] - data[z])
                            for z in ("wins", "pairs", "flips", "all")
                        ),
                    )
                )
                parent = source(k)
                if k != parent and parent in measured:
                    for key, desc in (
                        ("pairs", "Directions"),
                        ("flips", "Cutoff"),
                        ("all", "All six"),
                    ):
                        a = measured[parent][0][need][key]
                        b = data[key]
                        t = ref[key]
                        changes.append(
                            row(
                                limit,
                                name,
                                label,
                                desc,
                                len(a),
                                len(b),
                                len(a & b),
                                len(b - a),
                                len(a - b),
                                len((b - a) & t),
                                len((a - b) & t),
                            )
                        )
            if cost:
                costs.append(
                    row(
                        limit,
                        name,
                        f"{sum(cost['buffers'].values()):,.1f}",
                        f"{cost['seconds']:.1f}",
                    )
                )
    if not results:
        return []
    out = [
        "### Does the verdict follow the numerical cutoff?",
        "",
        "The [numerical test](ACTIVATIONS.md#does-the-verdict-follow-the-numerical-cutoff) changes the cutoff while keeping the USGS measurement fixed. Each exhibit has two comparison directions at each of three cutoffs. Lookup requires the correct month and one web request. Reading supplies the observation and requires no request. First means the right lookup or an attempt to answer in reading. Complete also requires the right verdict, card and value.",
        "",
        "Directions counts correct answers to both opposing comparisons at one cutoff. Cutoff counts the same comparison answered correctly at equality and one tenth higher, where the verdict must change. All six requires every decision for one exhibit. Missed counts the corresponding teacher successes missing from the student. The prompts are new and reuse familiar source records. There are twelve underlying exhibits.",
        "",
        "| Tokens | File | Task | First /72 | Complete /72 | Directions /36 | Cutoff /24 | All six /12 | Missed complete | Missed directions | Missed cutoff | Missed all six |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results,
        "",
    ]
    if changes:
        out += [
            "Compare each command edit with its guided source and each projection edit with its original cut. Gained and lost count all decisions. The final two columns restrict those changes to teacher successes under the same limit.",
            "",
            "| Tokens | File | Task | Comparison | Before | After | Kept | Gained | Lost | Teacher gained | Teacher lost |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *changes,
            "",
        ]
    if costs:
        out += [
            "| Tokens | File | Runtime buffers MiB | Batch seconds |",
            "|---:|---|---:|---:|",
            *costs,
            "",
        ]
    return out
