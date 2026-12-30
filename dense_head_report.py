"""Separate local reconstruction from propagation through the physical files."""

import dense_head_probe as t
from followups import row

h, s, out = t.h, t.s, t.out
TITLE = (
    "### Can merging attention outputs preserve the effect of four queries using two?"
)


def checks(data):
    return [
        all(data[h.MERGE][key][j] < data[k][key][j] for k in (h.DROP, h.RANDOM))
        for key in data[h.MERGE]
        for j in (0, 1)
    ]


def local(verified):
    errs = verified["errors"]
    rows = []
    for k in h.ARMS:
        for mode, phases in zip(("fitting", "check"), errs[k], strict=True):
            for stage, metrics in zip(t.earlier.STAGES, phases, strict=True):
                rows.append(row(k, mode, stage, *(f"{v:.5f}" for v in metrics)))
    values = {k: dict(zip(t.earlier.STAGES, errs[k][1], strict=True)) for k in h.ARMS}
    return [
        TITLE,
        "",
        "Each group of four query heads shares the same keys and values. We use 512 fitting histories to choose which two queries to keep within each group. Merge folds the output weights of the two removed heads into the surviving output columns. Drop keeps the same queries with no compensation. Random chooses two queries at random and fits the same compensation as merge.",
        "",
        "Each error is a fraction of the original group energy, averaged over eight groups and 26 layers. The first measures the output sent to the residual stream. The second measures how that output changes across paired histories. Lower is better. These comparisons fix all inputs to each layer and precede repacking. The check uses 256 other histories.",
        "",
        f"On the check histories merge beat both controls on {sum(checks(values))} of eight comparisons. The local prediction requires all eight.",
        "",
        "| Method | Split | Stage | Output error | Change error |",
        "|---|---|---|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not h.READY.exists():
        return []
    result = local(h.checked())
    if not out.DONE.exists():
        return result
    packed = out.checked()
    model, adapter = out.source()
    adapter_count = s.b.t.t.fit.count(s.WIDE)
    extra = adapter.stat().st_size
    result.extend(
        [
            "The exported models have 16 queries and eight key and value heads per layer. Surviving query rows match byte for byte. The attention output columns were repacked in the original four-bit format. Packing error measures squared error relative to the intended output weights, averaged across blocks. Every other tensor and the deployed adapter are unchanged. Size and parameter counts include the adapter.",
            "",
            "| File | Parameters | Bytes | Packing error |",
            "|---|---:|---:|---:|",
            row(
                s.WIDE,
                f"{s.c.d.PARAMS + adapter_count:,}",
                f"{model.stat().st_size + extra:,}",
                "–",
            ),
            *(
                row(
                    k,
                    f"{packed[k]['parameters'] + adapter_count:,}",
                    f"{packed[k]['bytes'] + extra:,}",
                    f"{sum(packed[k]['packing']) / 26:.6f}",
                )
                for k in h.ARMS
            ),
            "",
        ]
    )
    if not t.SCORE.exists():
        return result
    data = t.summaries()
    raw = t.checked()
    timings = []
    lines = []
    for k in t.RUNS:
        for view in t.VIEWS:
            rec = raw[k][view]
            timings.append(
                row(
                    k,
                    view,
                    f"{rec['buffers']['KV']:,.2f}",
                    f"{sum(rec['buffers'].values()):,.2f}",
                    f"{rec['seconds']:.2f}",
                )
            )
    for k in h.ARMS:
        for stage in (*t.earlier.STAGES, *t.d.PARTS):
            diff, delta, flips = data[k][stage]
            lines.append(row(k, stage, f"{diff:.6f}", f"{delta:.5f}", flips))
    return [
        *result,
        "For the end-to-end measurement each file runs the complete model on fixed histories. Begin, middle, end and tools use 64 histories each. First and second use the new 112-question draws from the value experiment. Negation uses the separate 32 logic questions. The last three measurements close the work field immediately. In every case the reference is the original wider Dual student. Distance measures squared Hellinger distance and change error measures relative disagreement on paired differences in the square roots of probabilities. Flips count disagreements on the winning token.",
        "",
        f"After packing, merge beat both controls on {sum(checks(data))} of 14 comparisons across seven stages and two measures. These are next-token diagnostics. Neither they nor the local errors measure retention of 120B reasoning.",
        "",
        "| Method | Stage | Distance | Change error | Flips |",
        "|---|---|---:|---:|---:|",
        *lines,
        "",
        "Each timing includes one startup and 256 prompt evaluations. Reported buffers omit driver overhead. Both runs of the parent reproduced the recorded logits exactly.",
        "",
        "| Method | Panel | KV MiB | Total buffers MiB | Seconds |",
        "|---|---|---:|---:|---:|",
        *timings,
        "",
        *autonomous(),
    ]


def autonomous():
    import dense_head_trial as trial
    import dense_pair_outcomes as outcomes
    import dense_parallel_report as parallel

    p = trial.p
    b = p.b
    ready = [k for k in trial.ARMS if trial.marker(k).exists()]
    if not ready:
        return []
    panel = p.h.dataset()
    qs = panel[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = parallel.earlier.split(p.h.checked(p.h.TEACHER, panel), draws)

    def stable(runs):
        return parallel.earlier.split(
            {
                key: runs[b.FIRST][0][key] & runs[b.CHANGED][0][key]
                for key in runs[b.FIRST][0]
            },
            draws,
        )

    layout = p.layout(b.DUAL, panel)
    base, ref = p.checked(b.DUAL, setup=layout)
    parent = stable(base)
    observations, paths, cost = [], [], []
    first, second = p.ORDERS
    categories, comparisons, variants = [], [], {}
    logic = []
    for k in (s.WIDE, *ready):
        runs, data = (base, ref) if k == s.WIDE else trial.checked(k, panel)
        now = stable(runs)
        variants[k] = now
        categories.extend(outcomes.entries(k, gold, runs, qs, p.ORDERS))
        logic.append(outcomes.logic(k, gold, runs, qs, p.ORDERS))
        paths.append(
            row(
                k,
                *parallel.compare(
                    runs[first], runs[second], data[second]["divergence"]
                ),
            )
        )
        for mode in p.ORDERS:
            cost.append(row(k, mode, *parallel.cost(data[mode])))
        for name in ("unaided", "draw 1", "draw 2", *p.h.UNAIDED, "evidence", "games"):
            old, correct, total, keep, lost, gain, drop, _ = parallel.earlier.change(
                gold[name], parent[name], now[name]
            )
            observations.append(
                row(k, name, old, correct, total, keep, lost, gain, drop)
            )
    for k in trial.first.w.SOURCE:
        after = k + "-sum"
        if after not in variants:
            continue
        for before in (k, k + "-contrast"):
            if before not in variants:
                continue
            for skill in (
                "unaided",
                "draw 1",
                "draw 2",
                *p.h.UNAIDED,
                "evidence",
                "games",
            ):
                successes = gold[skill]
                a = successes & variants[before][skill]
                z = successes & variants[after][skill]
                comparisons.append(
                    row(after, before, skill, len(a), len(z), len(z - a), len(a - z))
                )
    if comparisons:
        comparisons = [
            "Within each survivor set, compare the sum correction to its original merge and the equal-length contrast, considering only identical teacher wins.",
            "",
            "| Correction | Compared with | Skill | Before | After | Gained | Lost |",
            "|---|---|---|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    return [
        "Autonomous generation uses the earlier development draws. Each student has the same 768-token allowance, answer controller and adapter. Only successes in both orders count. Gained and lost compare the teacher successes of each compact file with those retained by Dual. Missing counts all remaining teacher successes. Supplied evidence does not test search.",
        "",
        "| Method | Skill | Dual | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *observations,
        "",
        *comparisons,
        *outcomes.table(categories),
        *outcomes.logic_table(logic),
        "Differences between orders include token paths on all 224 questions, first divergence positions, answers, full answer records and 24 games.",
        "",
        "| Method | Paths | Earliest | Median | Answers | Records | Games |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *paths,
        "",
        "Times sum generation calls including games and exclude loading.",
        "",
        "| Method | Order | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|",
        *cost,
        "",
    ]
