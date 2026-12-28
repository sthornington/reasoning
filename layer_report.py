"""Paired behavior and cost of physically reallocated feed-forward blocks."""

import layer_trial as t
from followups import row

a = t.a


def sets(scores):
    return (
        scores["measure"]["wins"],
        scores["rooms"]["wins"],
        scores["tools"]["tools"],
        scores["rules"][2],
        scores["logic"]["pairs"],
        scores["logic"]["games"],
    )


def compare(before, after):
    return [len(p - q) for p, q in zip(sets(before), sets(after), strict=True)]


def report():
    if not t.marker(t.BASE).exists():
        return []
    results = {k: t.checked(k) for k in t.FILES if t.marker(k).exists()}
    teacher = {
        "measure": t.t.checked("teacher", t.MODE),
        "rooms": t.v.checked("teacher"),
        "logic": t.quick.checked("teacher"),
        "rules": t.rules.checked("teacher", t.MODE),
        "tools": t.tools.checked("teacher", t.MODE),
    }
    lines = [
        "## Can we protect a decision by moving capacity between layers?",
        "",
        "The [deployment test](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) starts from the 19-layer ordering. Add restores all deleted blocks in four layers. Move restores those layers and removes the same number of blocks elsewhere. Extra cut only removes the same 36 blocks without restoring any layers. High and low refer to the four largest and smallest effects measured on parcel prompts. Random is a single seeded placement. The restored layers include their original empty channels. The test uses 24 tokens per reply and reuses development problems.",
        "",
    ]
    if a.CONTROL in results:
        match = t.agreement(results[t.BASE][1], results[a.CONTROL][1])
        failed = [k for k, v in match.items() if not v]
        lines.extend(
            [
                "The cut with a scalar width ran in the stock runtime. We verified that the file using an array of identical widths had the same tensor bytes. "
                + (
                    "The following panels produced different recorded outputs after changing the header and runtime together. Interpret small differences cautiously. "
                    + ", ".join(failed)
                    + "."
                    if failed
                    else "The separate runtime reproduced the recorded responses on all five panels exactly."
                ),
                "",
            ]
        )
    choices = []
    lost = []
    resources = []
    baseline = results.get(a.CONTROL, results[t.BASE])[0]
    for label, sc in [("120B teacher", teacher)] + [
        (t.FILES[k], stats) for k, (stats, _) in results.items()
    ]:
        choices.append(
            row(
                label,
                *(
                    sc[p][metric]
                    for p in ("measure", "rooms")
                    for metric in ("known", "missing", "all")
                ),
                len(sc["tools"]["tools"]),
                len(sc["tools"]["pairs"]),
                sc["tools"]["read"],
                len(sc["rules"][2]),
                len(sc["logic"]["pairs"]),
                len(sc["logic"]["games"]),
            )
        )
        if label != "120B teacher":
            lost.append(row(label, *compare(teacher, sc), *compare(baseline, sc)))
    for k, (_, rec) in results.items():
        info = t.file_info(k)[1]
        padding = info.get(
            "padding", a.b.f.N * a.b.f.EXTRA * 3 * a.b.f.HIDDEN if k == t.INTACT else 0
        )
        resources.append(
            row(
                t.FILES[k],
                f"{info['parameters']:,}",
                f"{padding:,}",
                f"{info['bytes']:,}",
                f"{sum(rec['buffers'].values()):,.2f}",
                f"{rec['seconds']:.2f}",
            )
        )
    lines.extend(
        [
            "Each of the first two panels has 128 answerable questions, 32 missing records and 16 groups. A group needs ten correct replies. Tools requires both the correct calls and the cited answer in the changed catalog. Both requires that in both directions. Reading supplies the evidence. Maps require 18 correct rule answers. Unaided counts paired reasoning problems. Games count wins.",
            "",
            "| File | Measured | Absent | Groups | Rooms | Absent | Groups | Tools /72 | Both /36 | Reading /24 | Maps /16 | Unaided /112 | Games /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *choices,
            "",
            "### Which earlier successes did the allocation lose?",
            "",
            "First compare to the 120B teacher, then to the unmodified cut with array widths when available. Count earlier wins that failed, even when the model gained an equal number of different wins. The two evidence panels here include missing records.",
            "",
            "| File | Teacher measurements | Rooms | Tools | Maps | Unaided | Games | Cut measurements | Rooms | Tools | Maps | Unaided | Games |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *lost,
            "",
            "### What does moving the channels cost?",
            "",
            "Stored parameters include the padding column counts across all three projections. GPU memory sums the reported model, compute and cache buffers. Seconds time one batched run of all five panels, excluding model startup and tool execution. Reply lengths vary. The array format requires a per-layer loader for this architecture in our local runtime.",
            "",
            "| File | Parameters | Of which padding | File bytes | GPU MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|",
            *resources,
            "",
        ]
    )
    return lines
