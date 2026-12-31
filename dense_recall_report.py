"""Aggregate causal selection, physical exports, held judgments and autonomous decisions."""

import dense_joint_report as prior
import dense_recall_trial as t
from dense_channel_report import table
from followups import row

f, j = t.f, t.j
tr = f.tr
START = "**Can the student internalize a repeated lookup?**"


def actions(solved):
    return {
        (i, flip) for i, flip, side in solved if side and (i, flip, False) in solved
    }


def report():
    if not tr.LOCK.is_file():
        return []
    choice = tr.selected()
    layer = choice["site"]
    lines = [
        START
        + " [Method](ACTIVATIONS.md#can-a-weight-edit-replace-a-useful-repeated-lookup). Freeze one layer on the prior panel using mean normalized error across both widths. Values below one beat the unchanged recipient on that margin metric. Trace seconds include repeated cases and both projection taps on the compact Eight file.",
        "",
        *table(
            "Width/Layer/Relative error",
            [row(w, layer, f"{choice['errors'][w][layer]:.6g}") for w in j.WIDTHS],
            1,
        ),
    ]
    traces = []
    for w in j.WIDTHS:
        if tr.marker(w).exists():
            info = tr.checked(w)
            traces.append(row(w, tr.SIZE, len(tr.REPLAY), f"{info['seconds']:.2f}"))
    if traces:
        lines += table("Width/Histories/Repeats/Seconds", traces, 1)
    if not f.DONE.exists():
        return lines
    exports = f.checked(verify=True)
    sizes, held, tools, costs, changes = [], [], [], [], []
    for w in (j.NARROW, j.WIDE):
        for m in (f.ORIGINAL, *f.arms(w)):
            info = t.identities(w, m)
            ratios = exports[f.key(w, m)]["errors"] if m != f.ORIGINAL else [1, 1]
            sizes.append(
                row(
                    w,
                    m,
                    info["parameters"],
                    info["bytes"],
                    *(f"{x:.6g}" for x in ratios),
                )
            )
        if not t.marker(w, f.RESET).exists():
            continue
        t.held_checked(w, f.RESET)
        base = None
        results = {}
        for m in (f.ORIGINAL, *f.arms(w)):
            counts, hits, doc = t.held_checked(w, m)
            results[m] = actions(hits)
            if base is None:
                base = doc["replies"]
            different = sum(z != x for z, x in zip(base, doc["replies"], strict=True))
            held.append(row(w, m, *counts, different))
            costs.append(
                row(
                    w,
                    m,
                    "held",
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for m in (f.OWN, f.CROSS):
            if m not in results:
                continue
            for k in (f.ORIGINAL, f.ZERO, f.OTHER, f.OWN):
                if k == m:
                    continue
                old, new = results[k], results[m]
                changes.append(
                    row(
                        w,
                        m,
                        k,
                        len(old),
                        len(new),
                        len(old & new),
                        len(new - old),
                        len(old - new),
                    )
                )
        if not t.marker(w, f.RESET, t.TOOLS).exists():
            continue
        import dense_report

        gold = dict(dense_report.teacher()[1])
        t.tool_checked(w, f.RESET)
        reference = t.prior.base.tool_checked(w, j.JOINT)
        compact = t.tool_checked(w, f.ORIGINAL)[0]
        for m in (f.ORIGINAL, *f.arms(w)):
            scores, doc = t.tool_checked(w, m)
            for k in ("search", "reading"):
                for label, ref in (("joint", reference), ("eight", compact)):
                    if label == m:
                        continue
                    tools.append(
                        row(
                            w,
                            m,
                            label,
                            k,
                            len(gold[k]),
                            len(scores[k]),
                            *prior.retained(ref[k], scores[k], gold[k]),
                        )
                    )
            data = doc["data"]
            costs.append(
                row(
                    w,
                    m,
                    "tools",
                    f"{sum(data['buffers'].values()):.2f}",
                    f"{sum(data[z]['seconds'] for z in ('first', 'second')):.2f}",
                )
            )
    lines.extend(
        [
            "Eight has the compact adapter alone. Self learns from the relevant repeat. Irrelevant learns from the other card. Zero adds the same projection with a zero output factor. Wide uses the projected 3.25B change. Error divides squared prediction error by the energy of the student's relevant repeat effect with projection inputs fixed. Only Fit names contributed to regression.",
            "",
            *table("Width/Correction/Parameters/Bytes/Fit error/Check error", sizes, 2),
        ]
    )
    if held:
        lines.extend(
            [
                "All 96 held questions use the short history. Each completed width reproduced all original Eight records on reload. Extra counts further requests. Correct requires both citations and verdict. Opposite and Swapped count pairs out of 48. Complete counts all four questions per name out of 24. Changed counts replies or lengths differing from Eight.",
                "",
                *table(
                    "Width/Correction/Extra/Answers/Citations/Verdict/Correct/Opposite/Swapped/Complete/Changed",
                    held,
                    2,
                ),
                "Gains and losses on complete opposite-question pairs.",
                "",
                *table(
                    "Width/Correction/Control/Before/After/Both/Gained/Lost", changes, 3
                ),
            ]
        )
    if tools:
        lines.extend(
            [
                "Autonomous decisions with matching tools and full replay on reload. Solved counts all correct answers. The last six columns count cases solved by the teacher.",
                "",
                *table(
                    "Width/Correction/Reference/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
                    tools,
                    4,
                ),
            ]
        )
    if costs:
        lines.extend(
            [
                "Reported server buffers and timed calls.",
                "",
                *table("Width/Correction/Task/MiB/Seconds", costs, 3),
            ]
        )
    return lines
