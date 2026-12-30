"""Aggregate finite checks and deployments of signed adapter projections."""

from collections import Counter

import dense_isolated_trial as bare
import dense_route_audit as audit
import dense_sensitivity_trial as t
from followups import row
from width_study import read

fit, study, v = t.fit, t.study, t.v
h = v.h


def offline(result):
    scores = result["scores"]
    effect = result["effect"]
    rows = []
    losses = {}
    for arm in ("off", "full", *fit.ARMS):
        items = scores[arm]
        losses[arm] = fit.balanced({name: rec[-1] for name, rec in items.items()})
        rows.append(
            row(
                arm,
                *(f"{items[name][-1]:.4f}" for name in fit.rank.SKILLS),
                f"{losses[arm]:.4f}",
                sum(rec[1] for rec in items.values()),
            )
        )
    cost = []
    for k in t.LAYOUTS:
        g = result["geometry"][k]
        start = t.p.PARENT_ADAPTER if k == fit.WIDE else fit.f.COUNT + t.s.EXTRA
        base = t.c.d.PARAMS if k == fit.WIDE else t.p.PARAMS
        size = t.p.paths(k)[0].stat().st_size
        prior = t.adapter(k, t.RESET).stat().st_size
        final = result["files"][k][fit.SORT]["bytes"]
        cost.append(
            row(
                k,
                f"{start:,}",
                f"{fit.nparams(k):,}",
                f"{base + fit.nparams(k):,}",
                f"{size + final:,}",
                f"{prior - final:,}",
                f"{max(x['error'] for x in g):.6f}",
                f"{max(abs((x['shares'][fit.MATCH] / x['shares'][fit.SORT]) ** 0.5 - 1) for x in g):.6f}",
            )
        )
    passed = all(losses[fit.SORT] < losses[a] for a in fit.ARMS if a != fit.SORT)
    n = sum(rec[0] for rec in scores["off"].values())
    return [
        "### Can a signed weight sort keep reasoning steps and tool calls?",
        "",
        "The [signed sort](ACTIVATIONS.md#can-the-effect-on-correct-tokens-separate-useful-search-weights-from-interference) ranks directions by their estimated effect on correct tokens. Off removes the adapter. Full uses the original four directions at each of 16 layers. Signed keeps the best two. Matched keeps the same weight norm as Signed at each layer. Energy uses the relative activation strengths. Opposite keeps the two discarded directions.",
        "",
        f"On the fitting examples the estimated change in balanced mean log probability from Off to Full was {effect['estimate']:+.5f} nats. The measured change was {effect['actual']:+.5f}. The absolute discrepancy was {abs(effect['estimate'] - effect['actual']):.5f}. This checks the approximation for the whole update only.",
        "",
        f"On the other split, lower losses are better. The model receives the correct preceding tokens. Average within each example, then each skill. The first five skills together and the two calculation skills together each receive half the weight. Each calculation skill contains just one pair. Changed counts leading predictions different from Off across {n:,} tokens. Repeating Off restored every prediction and loss. The prediction that Signed would beat all three other rank-two files on balanced loss {'passed' if passed else 'failed'}.",
        "",
        "| Adapter | Database | Web | Verdict | Logic | Riddle | Arithmetic | Ordering | Balanced | Changed |",
        "|---|" + "---:|" * 9,
        *rows,
        "",
        "The compact files keep four additional directions in layer 20. All variants of each layout have the same size. Saved bytes come from shrinking the adapter only. Error is the maximum relative error in reconstructing the original four directions by adding Signed and Opposite. Norm gap is the largest relative weight norm difference from Matched.",
        "",
        "| File | Original adapter parameters | New adapter parameters | Total parameters | Total bytes | Saved bytes | Error | Norm gap |",
        "|---|" + "---:|" * 7,
        *cost,
        "",
    ]


def reference(k, mode, panel):
    if k == fit.WIDE:
        return (
            v.t.checked(t.c.PARENT, "direct")
            if mode == v.TOOLS
            else h.checked(t.c.PARENT, panel)
        )
    return bare.checked(bare.key(k, bare.BARE), mode, inputs=panel)


def lost_steps(known, correct, stages):
    losses = known - correct
    counts = Counter(stages[key] for key in losses)
    if set(counts) - (set(audit.CODES) - {"success"}):
        raise ValueError("Unexplained search loss")
    return [len(losses), *(counts[code] for code in audit.CODES[:-1])]


def deployment(mode, teachers):
    if not any(study.marker(k, fit.SORT, mode).exists() for k in t.LAYOUTS):
        return []
    tools = mode == v.TOOLS
    panel = None if tools else h.dataset()
    teacher = teachers()[1] if tools else h.checked(h.TEACHER, panel)
    skills = (
        ("search", "reading") if tools else ("unaided", *h.UNAIDED, "evidence", "games")
    )
    rows, costs, failures = [], [], []
    for k in t.LAYOUTS:
        if not study.marker(k, fit.SORT, mode).exists():
            continue
        off, full = reference(k, mode, panel), t.original(k, mode, panel)
        for arm in t.ORDER:
            dest = study.marker(k, arm, mode)
            if not dest.exists():
                continue
            now = study.checked(study.key(k, arm), mode, inputs=panel)
            if tools:
                stages = audit.stages(dest, now)
                for label, source in (
                    ("Full", full["search"]),
                    ("Shared", full["search"] & teacher["search"]),
                ):
                    failures.append(
                        row(k, arm, label, *lost_steps(source, now["search"], stages))
                    )
            for task in skills:
                a, b, x, y = off[task], full[task], now[task], teacher[task]
                rows.append(
                    row(
                        k,
                        arm,
                        task,
                        len(x),
                        len(a),
                        len(a - x),
                        len(b),
                        len(x - b),
                        len(b - x),
                        len(y),
                        len(y - x),
                        len(x - y),
                        len((b & y) - x),
                    )
                )
            doc = read(dest)
            data = doc["data"] if tools else doc
            seconds = (
                sum(data[g]["seconds"] for g in ("first", "second"))
                if tools
                else sum(x[0] for x in data["calls"])
            )
            costs.append(
                row(k, arm, f"{sum(data['buffers'].values()):,.2f}", f"{seconds:,.2f}")
            )
    out = [
        "### Can the signed projection complete searches?"
        if tools
        else "### Can the signed projection sustain independent reasoning?",
        "",
        "All students have 24 tokens per tool action on 192 searches and 48 readings. The 120B teacher has up to 768."
        if tools
        else "All models have 768 tokens per turn. Unaided combines 96 pairs across six skills. Evidence has 16 pairs. The 24 games require interactive actions.",
        "",
        "Off removes all adapter weights. Full uses the starting adapter for this layout, including four extra directions for the compact files. Restore must repeat Full exactly. Gained and Lost compare with Full. Missed and Extra compare with the teacher. Shared lost counts teacher successes kept by Full and lost by this file.",
        "",
        "| File | Sort | Task | Solved | Off | Lost from off | Full | Gained | Lost | Teacher | Missed | Extra | Shared lost |",
        "|---|---|---|" + "---:|" * 10,
        *rows,
        "",
        "Buffers are runtime allocations. Time sums generation calls for this panel.",
        "",
        "| File | Sort | MiB | Seconds |",
        "|---|---|---:|---:|",
        *costs,
        "",
    ]
    if tools:
        out.extend(
            [
                "### Where did the rank-two files lose searches?",
                "",
                "Count each loss at the first incorrect action. Full covers originally solved searches. Shared restricts those same losses to searches the teacher solved too. The first four causes are opening errors. Later means a wrong subsequent lookup. Extra means another call after obtaining all required records. Invalid covers a missing or malformed final reply. A wrong identifier or observation counts as a citation error.",
                "",
                "| File | Sort | Prior success | Lost | Wrong source | Wrong key | Answered early | Opening format | Later | Extra | Invalid | Citation | Verdict |",
                "|---|---|---|" + "---:|" * 10,
                *failures,
                "",
            ]
        )
    return out


def report(teachers):
    if not fit.DONE.exists():
        return []
    return [
        *offline(fit.records()),
        *deployment(v.TOOLS, teachers),
        *deployment(v.THINK, teachers),
    ]
