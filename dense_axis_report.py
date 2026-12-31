"""Aggregate paired record-order tests, six-condition selections and deployment."""

from decimal import Decimal
from statistics import fmean

import dense_axis_trial as t
import dense_card_report as card
from followups import row

o, f, u, e = t.o, t.f, t.u, t.e
g, a = f.g, f.a


def breakdown(items, outputs):
    # Identical midpoint questions have a single answer in the accuracy table.
    _, indices = o.distinct(items)
    seen, extra, entries = set(), {}, {}
    for q, j in zip(items, indices, strict=True):
        key = q["key"]
        verdict, cited, solved = o.b.score(q, outputs[j], 24)
        wrong = bool(verdict and outputs[j][0].split()[1] != q["card"])
        distractor = bool(
            verdict
            and not wrong
            and Decimal(outputs[j][0].split()[2]) == Decimal(q["other"]) / 10
        )
        extra[key] = distractor
        if j not in seen:
            entries[j] = (
                key[0],
                key[3],
                solved,
                cited,
                distractor,
                wrong,
                verdict is None,
            )
            seen.add(j)
    return entries, extra


def comparison(matched, extra, split, pos):
    choices = {k: v for k, v in matched.items() if k[0] // 8 == split and k[2] == pos}
    if len(choices) != 32:
        raise ValueError("Missing matched edit")
    by_role = []
    for role in o.ROLES:
        trials = [d[role] for d in choices.values()]
        twice = []
        for (i, low, p, op), outcome in choices.items():
            high = (not low) if role == "value" else low
            if all(extra[i, high, role, p, s, op] for s in (-1, 1)):
                twice.append(outcome[role])
        by_role.append(
            (
                role,
                sum(v[0] for v in trials),
                sum(v[1] for v in trials),
                sum(v[1] and v[2] for v in trials),
                len(twice),
                sum(v[2] for v in twice),
            )
        )
    names = {}
    common = []
    for key, v in choices.items():
        x, y = (v[k] for k in o.ROLES)
        if x[1] and y[1]:
            names.setdefault(key[0], []).append(x[2] - y[2])
            common.append((x[2], y[2]))
    diff = [fmean(s) for s in names.values()]
    return by_role, (
        len(common),
        sum(v[0] for v in common),
        sum(v[1] for v in common),
        len(names),
        *card.r.interval(diff),
    )


def orders(results):
    if not results:
        return []
    items = list(o.cases())
    totals, detail, paired, times = [], [], [], []
    for arm, (cfg, data, scores) in results.items():
        hits, cited, _, groups, matched = scores["order"]
        first = data["order"][e.ORDERS[0]]
        entries, extra = breakdown(items, first["outputs"])
        if len(hits) != sum(v[2] for v in entries.values()) or len(cited) != sum(
            v[3] for v in entries.values()
        ):
            raise ValueError("Miscounted outcomes")
        for split in (0, 1):
            for pos in o.POSITIONS:
                prefix = (arm, split + 1, pos)
                batch = [
                    v for v in entries.values() if v[0] // 8 == split and v[1] == pos
                ]
                if len(batch) != 96:
                    raise ValueError("Missing unique responses")
                totals.append(
                    row(*prefix, *(sum(q[j] for q in batch) for j in range(2, 7)))
                )
                counts, common = comparison(matched, extra, split, pos)
                detail.extend(row(*prefix, *v) for v in counts)
                paired.append(row(*prefix, *common))
        for order in e.ORDERS:
            run = data["order"][order]
            times.append(
                row(
                    arm,
                    cfg["owner"],
                    order,
                    len(hits),
                    len(groups),
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{sum(data['buffers'].values()):.2f}",
                    run["tokens"],
                    f"{run['seconds']:.2f}",
                )
            )
    return [
        "**Record order at equal distance.** The [matched test](ACTIVATIONS.md#does-the-comparison-depend-on-record-order-at-the-same-distance) fixes the gap at two tenths. All 384 distinct requests run twice. Reversing the request queue must reproduce every action and token count. An eight-answer group requires every combination of record order, question direction and unrelated value to be correct with both citations. Seconds cover batched generation including prompt processing. Buffers exclude peak overhead.",
        "",
        "| File | Owner | Queue | Correct /384 | Groups /64 | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *times,
        "",
        "Position refers to the relevant measurement in the supplied evidence. Each split uses eight names. Target and extra both require the right card. Other numeric errors can occur with a correct card. A repeated midpoint contributes once here. The target event label always ends in a, so a correct citation alone cannot establish that the model matched the month.",
        "",
        "| File | Split | Position | Correct /96 | Target cited | Extra cited | Wrong card | No verdict |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Move one digit of the extra record across either the target value or the question threshold. Each contrast uses 32 pairs. Count changed verdicts only within the indicated set of pairs citing the same type of record twice. A midpoint can participate in both contrasts.",
        "",
        "| File | Split | Position | Crossed | Two verdicts | Both target | Flips | Both extra | Flips |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
        *detail,
        "",
        "Require correct citations for both sides of both edits before comparing flips. Compute the value flip rate minus the threshold flip rate for each qualifying name. The interval resamples those names 2,000 times. Names without a qualifying contrast have no weight. Compare with unconditional accuracy above.",
        "",
        "| File | Split | Position | Matched /32 | Value flips | Threshold flips | Names /8 | Mean difference | 95% interval |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
        *paired,
        "",
    ]


def guard():
    if not g.FIT.exists():
        return []
    rows, desc = [], []
    wide = u.plans()[u.UNION]
    ref = a.mask(wide)
    pairs = a.exchanges(wide)
    plans, profiles, _ = g.checked()

    def add(title, values):
        for rule, layers in plans.items():
            key = a.mask(layers)
            change = g.differences(values[key], values[ref])
            rows.append(
                row(
                    title,
                    rule,
                    *pairs[key],
                    *(f"{v:+.5f}" for v in [*change, max(change)]),
                )
            )

    add("Fit", profiles)
    total = sum(max(g.differences(profiles[k], profiles[ref])) <= 0 for k in pairs)
    desc.append(
        f"**Six conditions.** Of 60 exchanges, {total} avoided any increase on fitting names. The four rules selected {len(set(map(tuple, plans.values())))} distinct placements. Guard minimizes the largest increase. Each entry is a change in loss relative to Union, so positive numbers indicate damage. The last two tasks use the mean worst loss within a group. The [selection protocol](ACTIVATIONS.md#can-one-placement-protect-both-the-first-call-and-the-final-decision) fixes each rule before evaluating the other names."
    )
    if g.TEST.exists():
        add("Check gates", g.checked(True)[1])
    if f.TEST.exists():
        data = f.replay()
        files = f.checked()
        actual = {
            ref if k == u.UNION else a.mask(plans[k]): g.costs(
                g.split(True), p, a.inputs()[a.N :], q
            )
            for k, (p, q) in data.items()
        }
        add("Check files", actual)
        owners = {r["owner"] for r in files.values()}
        desc.extend(
            [
                "",
                f"The four physical tests use {len(owners)} distinct owners. Each export including its adapter has {files[g.GUARD]['parameters']:,} parameters and {files[g.GUARD]['bytes']:,} bytes. Repeated owners are a replay check.",
            ]
        )
    return [
        *desc,
        "",
        "| Stage | Rule | Narrow | Restore | "
        + " | ".join(g.CONDITIONS)
        + " | Largest |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def outcomes(results):
    from dense_report import teacher

    methods = [k for k in f.RULES if k in results]
    if not methods:
        return []
    teachers = teacher()
    golds = t.b.checked(t.b.TEACHER)[2]
    rows, paired, costs, other = [], [], [], []
    history = {}
    for k in (u.D, u.UNION, *methods):
        if k in methods:
            _, record, score = results[k]
            data = record["catalog"]
            hits = score["search"]
            supplied = score["history"]
            boundary = score["boundary"]
        else:
            _, data, ref = e.checked(k)
            hits = ref[e.STATIC][0]
            supplied = t.h.checked(k)
            boundary = t.b.checked(k)[2][e.ORDERS[0]]
        costs.append(card.cost(k, e.STATIC, data))
        history[k] = {
            **hits,
            "pairs": card.pairs(hits["search"]),
            "boundary": boundary["groups"],
        }
        other.append(
            row(
                k,
                len(hits["search"]),
                len(supplied[1]),
                len(supplied[2]),
                len(boundary["grounded"]),
                len(boundary["solved"]),
                len(boundary["groups"]),
            )
        )
        for budget, gold in zip(t.b.BUDGETS, teachers, strict=True):
            target = {
                **gold,
                "pairs": card.pairs(gold["search"]),
                "boundary": golds[str(budget)]["groups"],
            }
            for task, before in history[u.D].items():
                rows.append(
                    row(
                        k,
                        budget,
                        task,
                        *card.r.broad.earlier.overlap(
                            target[task], before, history[k][task]
                        ),
                    )
                )
    groups = [
        {("Search " + tag, q["name"]) for q in bench.panel()}
        for tag, bench in (("A", e.g.t.task), ("B", e.g))
    ]
    if g.GUARD in history:
        for other_file in (u.UNION, a.WORST):
            for budget, teacher_hits in zip(t.b.BUDGETS, teachers, strict=True):
                sets = [
                    history[g.GUARD]["pairs"],
                    history[other_file]["pairs"],
                    card.pairs(teacher_hits["search"]),
                ]
                comparable = [
                    {(label, (name, condition)) for label, name, condition in s}
                    for s in sets
                ]
                paired.append(
                    row(
                        g.GUARD,
                        other_file,
                        budget,
                        *card.paired_changes(*comparable, groups),
                    )
                )
    return [
        "Independent search requires the full action path and both citations. Supplied gives each model the right calls. Boundary uses the earlier 240 synthetic histories, grouped in fours.",
        "",
        "| File | Searches /192 | Supplied /192 | Correct citations /192 | Boundary citations | Correct /240 | Groups /60 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *other,
        "",
        "Count gains and losses relative to wide Dual on teacher successes. Pairs require the model to find the evidence and correctly answer both opposite questions. Reading has no lookup. Boundary counts complete groups.",
        "",
        "| File | Teacher budget | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "First order of autonomous and reading requests, with loading and tool latency excluded.",
        "",
        "| File | Buffers MiB | Host gates MiB | Switches | Switch ms | Seconds | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
        *(
            [
                "Paired comparison of complete searches in both directions among the teacher's successes. Resample names separately within each catalog 2,000 times.",
                "",
                "| First | Second | Budget | Gained | Lost | Net | 95% interval |",
                "|---|---|---:|---:|---:|---:|---|",
                *paired,
                "",
            ]
            if paired
            else []
        ),
    ]


def one_probe():
    import dense_one_probe as pilot
    import dense_probe_limit as limit

    def counts(arm, stats):
        keys = (
            "opening",
            "ranked",
            "blind",
            "qualified",
            "determinate",
            "ambiguous",
            "tables",
            "solved",
            "both",
            "invalid",
        )
        return row(arm, *(stats[k] for k in keys))

    qs = list(pilot.tasks())
    zero = [["A" if key[2] == "open" else "0000", 4, True] for key, _, _ in qs]
    gold = [[v, 4, True] for _, _, v in qs]
    trials = [
        counts(label, pilot.score(qs, outputs)[0])
        for label, outputs in (("Fixed A and zeros", zero), ("Exact solver", gold))
    ]
    times = []
    breakdowns = []
    exact = {}
    teachers = []

    def add(name, record, cap):
        counts, solved = limit.breakdown(qs, record["rows"], cap)
        exact[name] = solved
        if name.startswith(pilot.TEACHER):
            teachers.append(name)
        for label in ("opening", "branches"):
            breakdowns.append(
                row(
                    name,
                    cap,
                    label,
                    *(
                        counts[label, key]
                        for key in ("correct", "wrong", "format", "timeout")
                    ),
                )
            )

    for arm in pilot.ARMS:
        if pilot.marker(arm).exists():
            cfg, data, (stats, _, _) = pilot.checked(arm)
            trials.append(counts(arm, stats))
            add(arm, data["trials"]["first"], cfg["budget"])
            for order, record in data["trials"].items():
                times.append(
                    row(
                        arm,
                        order,
                        cfg["budget"],
                        record["tokens"],
                        f"{record['seconds']:.2f}",
                        f"{sum(data['buffers'].values()):,.2f}"
                        if "buffers" in data
                        else "–",
                    )
                )
    if limit.DONE.exists():
        runs, extended = limit.checked()
        for cap, (stats, _, _) in extended.items():
            name = f"teacher {cap}"
            record = runs[str(cap)]
            add(name, record, cap)
            trials.append(counts(name, stats))
            times.append(
                row(
                    name,
                    "first",
                    cap,
                    record["tokens"],
                    f"{record['seconds']:.2f}",
                    "–",
                )
            )
    overlap = []
    for ref in teachers:
        for name, values in exact.items():
            if name == ref or (name in teachers and ref != pilot.TEACHER):
                continue
            for role in ("opening", "branches"):

                def restrict(hits, role=role):
                    return {k for k in hits if (k[-1] == "open") == (role == "opening")}

                old, new = restrict(exact[ref]), restrict(values)
                overlap.append(
                    row(
                        ref,
                        name,
                        role,
                        len(old),
                        len(old & new),
                        len(old - new),
                        len(new - old),
                    )
                )
    return [
        "**Choosing what to observe.** The [one-probe pilot](ACTIVATIONS.md#can-the-student-learn-which-observation-will-settle-a-question) asks for one action and then separately for all four outcomes under each possible action. In each of four fitting boards only the goal changes between two questions. Verified ranks by correct determinate answers. Blind ranks by how many answers the model considers determinate, without consulting the solution. Qualifying requires both rankings to select the uniquely informative action and all four of its outcomes to be correct. The training threshold is six qualifying goals. A fixed guess shows why verified ranking alone is insufficient.",
        "",
        "Bits and unknowns count correct determinate and ambiguous echoes. Tables require all twelve symbols for a goal. Solved requires the right opening and its four answers. Both requires solving both goals. No live follow-up echo or training occurs in this pilot.",
        "",
        "| File | Opening /8 | Verified /8 | Blind /8 | Qualifying /8 | Bits /48 | Unknowns /48 | Tables /8 | Solved /8 | Both /4 | Invalid /32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *trials,
        "",
        *(
            [
                "Batched generation excludes startup. Teacher and student runtimes and token budgets differ. Student answers must repeat in reverse order.",
                "",
                "| File | Queue | Limit | Tokens | Seconds | Buffers MiB |",
                "|---|---|---:|---:|---:|---:|",
                *times,
                "",
            ]
            if times
            else []
        ),
        *(
            [
                "[Budget check](ACTIVATIONS.md#is-the-120b-teacher-running-out-of-time-on-the-one-probe-game). The first teacher run uses 768 tokens. Branches require all four outcomes of one forced probe. Each file has eight openings and 24 branch requests. A timeout consumes the entire allowance.",
                "",
                "| File | Limit | Request | Exact | Wrong | Malformed | Timed out |",
                "|---|---:|---|---:|---:|---:|---:|",
                *breakdowns,
                "",
            ]
            if breakdowns
            else []
        ),
        *(
            [
                "Count overlap on exact requests. These are individual replies. The game requires the correct opening and its four outcomes together.",
                "",
                "| Reference | Compared | Request | Reference correct | Kept | Lost | Gained |",
                "|---|---|---|---:|---:|---:|---:|",
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
    ]


def months():
    import dense_month_map as mapping

    if not mapping.m.READY.exists():
        return []
    mapping.m.checked()
    lines = [
        "**Which month was requested?** The [month test](ACTIVATIONS.md#which-adapter-activations-carry-the-choice-of-month) verified 1,152 prompts in three sets. The month intervention changes one token in the card. The comparison between records changes only their order and preserves the correct answer. The third set is for physical edits.",
        "",
    ]
    if not mapping.FIT.exists():
        return lines
    rows = []
    for check in (False, True):
        if check and not mapping.TEST.exists():
            continue
        choices, measures = mapping.checked(check)
        path = mapping.TEST if check else mapping.FIT
        records = mapping.c.load(path, mapping.config(check))["runs"]
        start = 8 if check else 0
        names = mapping.m.checked()[start : start + 8]
        full = []
        for kind in mapping.m.KINDS:
            values = []
            for (items, _), rec in zip(names, records, strict=True):
                base = rec["base"]
                swapped = [base[j] for j in mapping.m.mapping(items, kind)]
                values.append(mapping.contrast(items, base, swapped, kind))
            full.extend(card.r.interval(values))
        rows.append(row("Check" if check else "Fit", "Full prompt", *full, "Reference"))
        for k in measures[0][mapping.m.MONTH]:
            entries = [
                card.r.interval([v[kind][k] for v in measures])
                for kind in mapping.m.KINDS
            ]
            rows.append(
                row(
                    "Check" if check else "Fit",
                    k,
                    *(item for cells in entries for item in cells),
                    ", ".join(key for key, v in choices.items() if v == k) or "–",
                )
            )
    return [
        *lines,
        "Swap one layer's four adapter coordinates from the other history and let later layers recompute. Month measures how far the next verdict moves toward the newly requested observation at the midpoint, after subtracting the two stable controls. Order measures the advantage of placing the relevant record first. Both use half the change in signed verdict log odds. The intervals resample eight entire names per set 2,000 times. These are interventions on wide Dual. Each weight edit needs a separate test.",
        "",
        "The full prompt row uses the same contrasts with all activations recomputed from the changed text. It gives a scale for the effects. Layer effects need not add up to that reference.",
        "",
        "| Set | Layer | Month | 95% interval | Order | 95% interval | Selection |",
        "|---|---:|---:|---|---:|---|---|",
        *rows,
        "",
    ]


def edit_results():
    import dense_month_trial as trial

    m_edit = trial.edit
    if not m_edit.INDEX.exists():
        return []
    manifest = m_edit.checked()
    changes, results, costs = [], [], []
    for k in m_edit.FILES:
        for arm in m_edit.CHANGES:
            _, count, norm = manifest[k]["edits"][arm]
            changes.append(row(k, arm, count, f"{norm:.6f}"))
    seen = {}
    for arm in m_edit.ARMS:
        for k in m_edit.FILES:
            if not trial.marker(k, arm).exists():
                continue
            cfg, data, metrics = trial.checked(k, arm)
            seen[k, arm] = metrics[-1]
            for kind, mid in (("Midpoint", True), ("Stable", False)):

                def take(values, mid=mid):
                    return {q for q in values if (q[-1] == 0) == mid}

                before = take(seen[k, m_edit.BASE])
                solved = take(metrics[-1])
                wide = seen.get((u.D, arm))
                if wide is None:
                    raise ValueError("Missing wide reference")
                results.append(
                    row(
                        k,
                        arm,
                        kind,
                        128 if mid else 256,
                        *(len(take(z)) for z in metrics),
                        len(solved - before),
                        len(before - solved),
                        len(take(wide) - solved),
                    )
                )
            for order, run in data["runs"].items():
                costs.append(
                    row(
                        k,
                        arm,
                        order,
                        cfg["parameters"],
                        cfg["bytes"],
                        f"{sum(data['buffers'].values()):.2f}",
                        run["tokens"],
                        f"{run['seconds']:.2f}",
                    )
                )
    return [
        "**Physical transfer.** The [four-coordinate edit](ACTIVATIONS.md#will-a-four-coordinate-edit-transfer-to-a-smaller-file) modifies the same output weights in Dual and Union. The shuffled control matches the size of the change before rounding. Report differences from each original file after rounding.",
        "",
        "| File | Rule | Changed weights | Frobenius norm |",
        "|---|---|---:|---:|",
        *changes,
        "",
        *(
            [
                "Use only the third set of eight names. Pairs require correct answers for both months, with citations. Groups require eight correct answers including both orders and question directions. There are 16 midpoint and 32 stable groups. Gained and lost compare complete groups within the same file against its unedited version. Missing counts the groups solved by wide Dual under the same rule but lost by Union.",
                "",
                "| File | Rule | Threshold | Tasks | Correct | Cited | Pairs | Groups | Gained | Lost | Missing |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *results,
                "",
                "Time covers generation and prompt processing. The reported buffer allocation excludes peak overhead. The final reopen must match the original model's complete responses.",
                "",
                "| File | Rule | Queue | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *costs,
                "",
            ]
            if results
            else []
        ),
    ]


def report():
    import dense_budget_report as budget
    import dense_deliberation_report as distilled
    import dense_number_report as previous

    results = {k: t.checked(k) for k in t.ORDER if t.marker(k).exists()}
    return [
        *orders(results),
        *one_probe(),
        *months(),
        *edit_results(),
        *distilled.report(),
        *budget.report(),
        *guard(),
        *outcomes(results),
        *previous.broad(card.panel.AXIS),
    ]
