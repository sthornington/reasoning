"""Aggregate teaching and transfer summaries. Never publish individual trials."""

import transfer_trial as u
from down_lora import tools_won
from width_study import read

p, r = u.p, u.r


def report():
    from followups import row

    if not r.DONE.exists():
        return []
    data = r.checked()
    scores = {
        r.SOURCE: data["reference"],
        **{k: v["scores"] for k, v in data["results"].items()},
    }
    lines = [
        "## Can changing names teach a smaller model to request the right record?",
        "",
        "All five edits use the same 1.71B file and [verified teacher paths](ACTIVATIONS.md#can-the-student-learn-which-name-to-use). Each full fit updates 52 scale vectors. Two additional files retain six attention and six feed-forward vectors from the new-name fit, selected by individual effects or sampled with a fixed seed.",
        "",
        "The two panels each have twelve prompts in six pairs. A pair requires preferring the correct name in both directions. Margin is the mean per-token log probability advantage over the other name. Exact requires every target token to rank first given the correct prefix. Only panel one selected the twelve vectors.",
        "",
        "| Scale edit | Exact /12 | Pairs /6 | Margin | New exact /12 | New pairs /6 | New margin |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            row(
                u.FILES[k],
                *(
                    v
                    for s in scores[k]
                    for v in (s["exact"], s["preferred"], f"{s['margin']:.3f}")
                ),
            )
            for k in (r.SOURCE, *r.FILES)
        ],
        "",
    ]
    mode = p.quick.MODE
    teacher = tools_won(p.lookup.checked("teacher", mode))
    parent = tools_won(p.lookup.checked(p.SOURCE, mode))
    rows, actions = [], []
    for k in (r.SOURCE, "fold-fit-protect", *r.FILES):
        if not p.marker(k).exists():
            continue
        a, b, c = p.replay(k)
        costs = read(p.marker(k))["resources"]
        won = tools_won(c)
        reading = c["reading"]
        actions.append(
            row(
                u.FILES[k],
                *(
                    sum(c[v][metric] for v in r.x.CONDITIONS)
                    for metric in ("first", "sufficient", "grounded")
                ),
                len(won),
                sum((v, n, False) in won for v, n, t in won if t),
                reading["immediate"],
                reading["extra"],
                reading["grounded"],
                len(reading["wins"]),
            )
        )
        rows.append(
            row(
                u.FILES[k],
                len(a["pairs"]),
                len(a["games"]),
                b[0],
                len(b[2]),
                len(won),
                len(parent - won),
                len(won - parent),
                len(teacher - won),
                len(c["reading"]["wins"]),
                f"{sum(costs['buffers'].values()):,.1f}",
                f"{costs['seconds']:.1f}",
            )
        )
    lines.extend(
        [
            "Each export has 1,711,438,848 parameters in 1,063,762,848 bytes. The table uses the independent runtime at 24 tokens per reply on the earlier tests. Lost and Added compare complete autonomous tool decisions against the 2.08B parent. Teacher lost counts the short-budget teacher's successes that this model missed. Time includes all three panels in the same student run.",
            "",
            "| File | Pairs /112 | Games /24 | Rules /288 | Maps /16 | Tools /72 | Lost | Added | Teacher lost | Reading /24 | GPU MiB | Seconds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "First counts correct initial requests. Enough requires retrieval of all needed evidence. Grounded also requires the correct decision and citations. Tools excludes extra calls. Both counts two correct opposite comparisons for the same subject and condition. On reading controls all evidence is supplied. Answered counts direct answers and Called counts unnecessary lookups. Invalid responses can fall in neither group.",
            "",
            "| File | First /72 | Enough /72 | Grounded /72 | Tools /72 | Both /36 | Answered /24 | Called /24 | Grounded /24 | Read /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *actions,
            "",
        ]
    )
    for mode, limit in u.e.pr.MODES.items():
        if not any(u.marker(k, mode).exists() for k in u.FILES):
            continue
        teacher = (
            u.checked("teacher", mode) if u.marker("teacher", mode).exists() else None
        )
        lines.extend(
            [
                f"### Different names, assignments and question wording at {limit} tokens",
                "",
                "All participants can retrieve the same local cards and archived observations. Reading supplies both. Pairs require two correct decisions for opposite comparisons with exactly the required calls. Complete subjects require all three evidence conditions in both directions. Lost and Added compare individual autonomous decisions against the 120B teacher at this budget. A dash means the teacher result is pending.",
                "",
                "| File | First /72 | Grounded /72 | Tools /72 | Lost | Added | Pairs /36 | Complete subjects /12 | Reading /24 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, label in u.FILES.items():
            if not u.marker(k, mode).exists():
                continue
            s = u.checked(k, mode)
            lines.append(
                row(
                    label,
                    s["first"],
                    s["grounded"],
                    len(s["tools"]),
                    len(teacher["tools"] - s["tools"]) if teacher else "–",
                    len(s["tools"] - teacher["tools"]) if teacher else "–",
                    len(s["pairs"]),
                    s["all"],
                    s["read"],
                )
            )
        lines.append("")
    return lines
