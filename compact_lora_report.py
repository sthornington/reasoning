"""Report separate and fused adapters against the same independent decisions."""

import compact_lora_trial as t
from down_lora import tools_won
from width_study import read

c, p, r, u = t.c, t.p, t.r, t.u


def report():
    import verdict_fit
    from followups import row
    from verdict_report import learned, outcomes

    if not c.DONE.exists():
        return t.position.report([])
    records = c.checked()
    if c.ROTATED.exists():
        records.update(c.checked(True))
    if verdict_fit.DONE.exists():
        records.update(verdict_fit.checked())
    base = p.budget(c.x.checked(p.SOURCE))
    rows = []
    for key in records:
        label = c.ALL[key]
        rec = records[key]
        scores = rec["scores"]
        separate = key in c.ADAPTERS
        rows.append(
            row(
                label,
                f"{base['parameters'] + (p.WIDTH + c.d.HIDDEN) * c.d.RANK * p.f.N * separate:,}",
                f"{rec['bytes'] + base['bytes'] * separate:,}",
                *(
                    v
                    for s in scores
                    for v in (s["exact"], s["preferred"], f"{s['margin']:.3f}")
                ),
            )
        )
    output = [
        "## Can a down-projection adapter repair the smaller model?",
        "",
        "The [rank-eight comparison](ACTIVATIONS.md#does-lora-work-after-the-larger-cut) uses the 1.71B protected model with 2,048 channels per layer. The original two adapters receive the same teacher paths with new names and update 692,224 values each. Their deployment counts include the zero padding needed by the runtime. Encode again repeats Q3 encoding without training. The merged files contain no separate adapter. The varied-order follow-up moves the supplied target card in the reading lessons and keeps both adapter placements fixed. [Threshold and verdict fits](ACTIVATIONS.md#can-we-repair-the-comparison) use a different map learned directly on this student.",
        "",
        "The name probes score a complete first request under supplied prefixes, the two-way preference within each pair, and the average log probability advantage per target token. Compare the two panels with the scale edits above. These are diagnostics before autonomous evaluation.",
        "",
        "| File | Parameters | Bytes | Exact /12 | Pairs /6 | Margin | New exact /12 | New pairs /6 | New margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    output.extend(learned({k: records[k] for k in c.CROSSED if k in records}))
    positions = []
    for mode, limit in c.e.pr.MODES.items():
        keys = [k for k in records if t.marker(k, mode).exists()]
        if not keys:
            continue
        refs = tools_won(p.lookup.checked("teacher", mode))
        parent = tools_won(p.lookup.checked(p.SOURCE, mode))
        old = (
            p.replay(r.SOURCE)[2]
            if mode == t.MODE
            else p.lookup.checked(r.SOURCE, mode)
        )
        teacher = (
            u.checked("teacher", mode)["tools"]
            if u.marker("teacher", mode).exists()
            else None
        )
        output.extend(
            [
                f"### Autonomous decisions after the edit at {limit} tokens",
                "",
                "Grounded requires the evidence, correct citations and verdict. Tools additionally requires exactly the needed calls in order. Lost and Added compare complete tool decisions with the protected 1.71B file. Parent lost and Teacher lost compare with the 2.08B model and 120B teacher at the same budget. Both requires correct decisions under both directions of comparison. New uses changed names, assignments, wording and comparison threshold. A dash means the corresponding teacher run is pending.",
                "",
                "| File | Grounded /72 | Tools /72 | Both /36 | Lost | Added | Parent lost | Teacher lost | Read /24 | New grounded /72 | New tools /72 | New teacher lost | New pairs /36 | New read /24 |",
                "|---|" + "---:|" * 13,
            ]
        )
        costs = []
        decisions = []
        for code, label in (
            ("teacher", "120B"),
            (p.SOURCE, "2.08B"),
            (r.SOURCE, "1.71B protected"),
        ):
            if code == r.SOURCE and mode == t.MODE:
                records_in = read(p.marker(code))["data"]["tools"]
            else:
                records_in = read(p.lookup.marker(code, mode))["rows"]
            decisions.append(row(label, *outcomes(records_in)))
        shared = t.config(keys[0], records, mode)
        for k in keys:
            a, b, result, new = t.checked(k, records, mode, shared=shared)
            wins = tools_won(result)
            output.append(
                row(
                    c.ALL[k],
                    sum(result[role]["grounded"] for role in c.x.CONDITIONS),
                    len(wins),
                    sum(
                        (role, name, False) in wins
                        for role, name, direction in wins
                        if direction
                    ),
                    len(tools_won(old) - wins),
                    len(wins - tools_won(old)),
                    len(parent - wins),
                    len(refs - wins),
                    len(result["reading"]["wins"]),
                    new["grounded"],
                    len(new["tools"]),
                    len(teacher - new["tools"]) if teacher is not None else "–",
                    len(new["pairs"]),
                    new["read"],
                )
            )
            data = read(t.marker(k, mode))["data"]
            decisions.append(row(c.ALL[k], *outcomes(data["tools"])))
            if mode == t.MODE:
                positions.append(
                    (
                        c.ALL[k],
                        t.position.score(data["position"], read(c.x.h.SNAPSHOT)),
                    )
                )
            costs.append(
                row(
                    c.ALL[k],
                    *(
                        [len(a["pairs"]), len(a["games"]), b[0], len(b[2])]
                        if a is not None
                        else []
                    ),
                    f"{sum(data['buffers'].values()):,.2f}",
                    f"{data['seconds']:.1f}",
                )
            )
        output.extend(
            [
                "",
                "For each original comparison pair, count cases where both runs made the required calls in order before the final turn. Count repeated YES or NO, missing verdicts and changed verdicts within that subset. A switch alone does not establish correctness. Each model reaches a different subset.",
                "",
                "| File | Reached /36 | Both YES | Both NO | Missing | Switched |",
                "|---|---:|---:|---:|---:|---:|",
                *decisions,
                "",
                "GPU buffers include any adapter. Time sums batched generation calls for both tool panels. At the short budget it also includes the unaided questions, games, rules and 144 position probes.",
                "",
            ]
        )
        if mode == t.MODE:
            output.extend(
                [
                    "| File | Pairs /112 | Games /24 | Rules /288 | Maps /16 | GPU MiB | Seconds |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
        else:
            output.extend(["| File | GPU MiB | Seconds |", "|---|---:|---:|"])
        output.extend([*costs, ""])
    return [*output, *t.position.report(positions)]
