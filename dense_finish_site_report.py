"""Summarize block swaps on matched prefixes without publishing the histories."""

from statistics import fmean

import dense_finish_site as m
from followups import row

TITLE = "### Which blocks affect when the student closes its work?"


def components(rows):
    values = m.effect(rows)[:3]
    return [*values, fmean(values), values[2] - fmean(values[:2])]


def table(plan, records):
    chosen, control = plan["choice"]
    lines = [
        f"On 32 fitting problems the largest average increase came from block {chosen}. Block {control} was closest to it in the size of the weight change. The last column subtracts the average opening and midpoint effect from the end effect.",
        "",
        "| Block | Weight norm | Beginning | Middle | End | Mean | End excess |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *(
            row(
                r["site"],
                f"{r['norm']:.4f}",
                *(f"{x:.4f}" for x in components(r["rows"])),
            )
            for r in plan["fit"]
        ),
        "",
    ]
    if not records:
        return lines + ["The two selected blocks await replication.", ""]
    changes, specific = [], []
    for record in records:
        for mode in m.MODES:
            measures = record[mode]
            changes.append(
                row(record["site"], mode, *(f"{x:.4f}" for x in components(measures)))
            )
            for name, values in zip(m.FILES, measures, strict=True):
                specific.append(
                    row(
                        record["site"],
                        mode,
                        name,
                        *(f"{x[2]} → {x[3]}" for x in values[:3]),
                        values[3][-1],
                    )
                )
    a, b = [m.average(r[m.BOTH]) for r in records]
    last = m.average(records[0][m.LAST])
    return lines + [
        "The second split has 64 other problems. All exchanges the block at every position. Final exchanges only the last position. History exchanges all earlier positions. Each loaded adapter reproduced its edit, and both original models reproduced their measurements afterward.",
        "",
        "| Block | Positions | Beginning | Middle | End | Mean | End excess |",
        "|---:|---|---:|---:|---:|---:|---:|",
        *changes,
        "",
        f"The selected block {'exceeded' if a > b else 'did not exceed'} the control on the mean effect. The final position alone {'met' if a > 0 and last >= a / 2 else 'missed'} the requirement of at least half a positive effect.",
        "",
        "Below, each arrow counts the original and edited greedy closures out of 64. Each row starts from its named recipient. The tool column counts changed next-token choices on 64 other histories. It does not score completed actions.",
        "",
        "| Block | Positions | Recipient | Beginning | Middle | End | Tool changes |",
        "|---:|---|---|---:|---:|---:|---:|",
        *specific,
        "",
    ]


def report():
    if not m.z.READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "The [block exchange](ACTIVATIONS.md#which-weights-change-the-decision-to-finish) measures the effect of replacing one adapter block in Dual with the corresponding weights from Self, and the reverse. We average the increase in closure log odds from adding that block and the decrease from taking it away. Both models receive the same work up to the measured point. This tests the reconstructed models. Complete native decisions need a separate test.",
        "",
    ]
    if not m.PLAN.exists():
        return lines + ["The block comparison is pending.", ""]
    return (
        lines
        + table(m.planned(), m.checked() if m.DONE.exists() else [])
        + autonomous()
    )


def outcomes(first, offset):
    calls = [s for _, batch in first["calls"] for _, s in batch]
    rows = first["rows"]
    if len(rows) != len(calls) or len(rows) - offset != 128:
        raise ValueError("Training overlap or missing decisions")
    held = calls[offset:]
    counts = [held.count(k) for k in ("closed", "limit", "early")]
    if sum(counts) != 128:
        raise ValueError("Unrecognized stopping decision")
    return [*counts, sum(r["length"] for r in rows[offset:])]


def autonomous():
    import dense_finish_site_trial as n
    import dense_partial_report as r

    available = [(a, b) for a in m.FILES for b in n.RANKS if n.marker(b, a).exists()]
    if not available:
        return []
    panel = n.t.study()
    gold = r.groups(panel[0], n.t.teacher(panel))
    stops, accuracy, cost = [], [], []
    for parent in m.FILES:
        base = None
        for rank in [None, *(b for a, b in available if a == parent)]:
            cfg, hits, orders = (
                n.old.checked(parent, panel)
                if rank is None
                else n.checked(rank, parent, panel)
            )
            label = f"{parent} {rank} {cfg['site']}" if rank else parent
            scores = r.groups(panel[0], hits)
            if rank is None:
                base = scores
            changed = sum(map(bool, orders[n.old.b.CHANGED]["divergence"]))
            result = outcomes(orders[n.old.b.FIRST], n.t.N)
            totals = [0] * 8
            for split, (right, groups) in scores.items():
                if split == "fit":
                    continue
                success = gold[split][0]
                original, complete = base[split]
                values = [
                    len(success),
                    *r.changes(success, original, right),
                    len(right),
                    len(groups),
                    len(complete - groups),
                ]
                totals = [a + b for a, b in zip(totals, values, strict=True)]
                accuracy.append(row(label, split, *values))
            accuracy.append(row(label, "all", *totals))
            stops.append(row(label, *result, changed))
            params = n.old.b.t.c.d.PARAMS + n.old.b.t.t.fit.count(n.t.K)
            for order in n.p.ORDERS:
                cost.append(
                    row(
                        label,
                        order,
                        f"{params:,}",
                        f"{cfg['bytes']:,}",
                        *r.parallel.cost(orders[order]),
                    )
                )
    return [
        "The [native trials](ACTIVATIONS.md#does-changing-the-closing-signal-alter-complete-decisions) name the original recipient first. Each edited file uses one block from the other student. Only the 128 questions withheld from deduction training count toward stopping and decisions. Stopping counts use the original order. Path changes compare both orders across all 224 questions.",
        "",
        "| File | Voluntary | Limit | Early | Tokens | Path changes |",
        "|---|---:|---:|---:|---:|---:|",
        *stops,
        "",
        "Correct decisions must repeat in both orders. Gains and losses count teacher successes relative to the recipient. Groups require all six answers or both answers on a negation pair. Lost groups count previously complete groups even when the teacher missed a member.",
        "",
        "| File | Split | Teacher | Kept | Missing | Gained | Lost | Correct | Groups | Lost groups |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *accuracy,
        "",
        "Resource totals include the 96 training examples in each run.",
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *cost,
        "",
    ]
