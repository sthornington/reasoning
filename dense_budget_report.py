"""Activation error and complete teacher comparisons for matched channel costs."""

import dense_budget_broad as r
import dense_deliberation_report as ref
from followups import row

trial, pack, t = r.a, r.pack, r.t
a = pack.alloc


def profiles():
    if not a.DONE.is_file():
        return []
    a.g.checked()
    docs = a.checked()
    rows = []
    sizes = []
    files = pack.checked() if pack.DONE.is_file() else {}
    for name, rec in docs.items():
        for part in ("training", "check"):
            score = rec[part]
            rows.append(
                row(
                    name,
                    part,
                    score["layer"],
                    score["view"],
                    *(f"{score[j]:.5f}" for j in ("peak", "mean", "pairs")),
                )
            )
        widths = rec["shape"]["widths"]
        sizes.append(
            row(
                name,
                sum(widths) // a.p.BLOCK,
                min(widths),
                max(widths),
                rec["shape"]["parameters"],
                files.get(name, {}).get("bytes", "–"),
            )
        )
    return [
        "**Can the worst activation error guide the next cut?** [Allocate whole channel groups](ACTIVATIONS.md#does-protecting-the-most-damaged-computation-help-a-substantially-narrower-file) with the same budgets for the adapted and unadapted layers. Peak minimizes the worst training error, breaking ties by mean error. Mean optimizes only the latter. Even uses the same number of groups everywhere. Local uses the earlier mask with the sliced wide adapter. All three new methods rank groups in the same order within each layer.",
        "",
        "Keep the preceding computation fixed. Measure squared output error divided by squared original output on four history types, four paired changes and a pooled earlier-position sample where available. Peak reports the largest error and its location. Mean gives each layer the same weight. Pairs averages the four paired errors across layers. Training covers 512 histories. Check covers a separate 256 previously used for diagnostics.",
        "",
        "| File | Split | Worst layer | Worst view | Peak | Mean | Pairs |",
        "|---|---|---:|---|---:|---:|---:|",
        *rows,
        "",
        "Each group holds 256 channels. Byte totals include the original precision, adapter and shape metadata. Variable widths require a slightly larger header. A dash indicates that the file is outside this export batch.",
        "",
        "| File | Groups | Minimum width | Maximum width | Parameters | Bytes |",
        "|---|---:|---:|---:|---:|---:|",
        *sizes,
        "",
    ]


def measures(panel):
    from dense_report import teacher

    ready = [k for k in trial.ORDER if trial.marker(k, panel).is_file()]
    if not ready:
        return []
    teachers = {}
    if panel == t.BOUND:
        for limit, values in t.b.checked(t.b.TEACHER)[2].items():
            teachers[limit, "comparisons"] = (values["solved"], values["groups"])
    else:
        for cap, slots in zip(ref.q.LIMITS, teacher(), strict=True):
            for key, hits in slots.items():
                teachers[cap, key] = (hits, ref.card.pairs(hits))
            for key in ref.q.SETS:
                res = ref.q.checked(key, cap)[1]
                teachers[cap, key] = (res[0], res[-1])
    rows, overlap, costs, words = [], [], [], []
    seen = {}
    for k in ready:
        cfg, data, results = trial.checked(k, panel)
        costs.extend(
            ref.expense(k, "unchanged" if k == pack.WIDE else k, cfg, data, panel)
        )
        groups = {}
        if panel == t.BOUND:
            q = results["boundary"]
            starts = [
                text.split()[0] if text.strip() else "" if done else "limit"
                for text, _, done in data["trials"][t.FIRST]["rows"]
            ]
            n = [
                sum(x in names for x in starts)
                for names in ({"YES", "NO"}, {"FACT"}, {"WEB"}, {"limit"})
            ]
            words.append(row(k, *n, len(starts) - sum(n)))
            groups["comparisons"] = (240, q["solved"], len(q["grounded"]), q["groups"])
        else:
            for key, n in (("search", 192), ("reading", 48)):
                groups[key] = (n, results[key], "–", ref.card.pairs(results[key]))
            for key, n in (("cold", 240), ("month", 384)):
                counts = results[key]
                groups[key] = (n, counts[0], len(counts[1]), counts[-1])
        seen[k] = groups
        for key, (n, hits, cited, complete) in groups.items():
            prior = seen[pack.WIDE][key]
            rows.append(
                row(
                    k,
                    key,
                    n,
                    len(hits),
                    cited,
                    len(complete),
                    len(hits - prior[1]),
                    len(prior[1] - hits),
                )
            )
            for (cap, name), gold in teachers.items():
                if name != key:
                    continue
                for unit, x, y, z in (
                    ("Items", gold[0], prior[1], hits),
                    ("Groups", gold[1], prior[3], complete),
                ):
                    overlap.append(row(k, key, unit, cap, *ref.compare(x, y, z)))
    return [
        "**Complete answers after physical narrowing.** All compact runs use 24 tokens per action, with exact replay under reversed request order. Comparisons and temperature require a cited verdict across four variations. Month requires eight correct responses per group. Searches and readings use opposite questions in pairs. Changes compare with the uncut wide student.",
        "",
        "| File | Task | Items | Correct | Cited | Complete groups | Items gained | Items lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Kept and missed split the teacher's solved items or groups. Gains and losses count changes on the same subset relative to wide Dual.",
        "",
        "| File | Task | Unit | Teacher cap | Teacher | Kept | Missed | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *overlap,
        "",
        *(
            [
                "First words describe attempted actions even when the remainder was invalid. No further lookup was available on these questions.",
                "",
                "| File | YES or NO | FACT | WEB | Limit | Other |",
                "|---|---:|---:|---:|---:|---:|",
                *words,
                "",
            ]
            if words
            else []
        ),
        *ref.cost_table(costs),
    ]


def openings():
    from statistics import median

    import dense_budget_force as branch
    import dense_verdict_complement as complement

    ready = [k for k in trial.ORDER if branch.marker(k).is_file()]
    if not ready:
        return []
    rows = []
    paired = []
    citations = []
    keys = [
        (q["identity"], q["step"], q["side"], q["above"]) for q in t.b.cases.cases()
    ]
    for k in ready:
        stats = branch.checked(k)
        records = branch.c.load(branch.marker(k), branch.config(k))
        paired.extend(complement.margin_rows(k, records, stats))
        citations.append(complement.citation_row(k, records, stats))
        scores = stats["hits"]
        if k == pack.WIDE:
            original = scores[branch.NATURAL]["solved"]
        upper = {keys[i] for i in stats["oracle"]}
        restricted = scores[branch.BEST]
        if not restricted["solved"] <= upper:
            raise ValueError("Violates the one-token bound")
        rows.append(
            row(
                k,
                stats["valid"],
                stats["yes"],
                len(stats["binary"]),
                f"{median(stats['costs']):.3f}",
                len(restricted["grounded"]),
                len(scores[branch.OTHER]["grounded"]),
                len(stats["both"]),
                len(restricted["solved"]),
                len(restricted["groups"]),
                len(upper),
                len(original - upper),
                len(original - restricted["solved"]),
            )
        )
    return [
        "**If only the first token changed.** [Compare both branches](ACTIVATIONS.md#did-the-smaller-files-lose-the-comparison-or-the-decision-to-stop-searching) on 240 questions. Starts counts unconstrained YES or NO openings. YES and binary count positive and correct verdicts when restricted to those two words. Penalty is the median logit gap to the best vocabulary token. Check citations on the preferred verdict, the opposite and both. Correct and groups use the preferred branch. Bound supplies the right verdict on each problem. The last columns count successes of wide Dual still missing under the bound and the two-way choice. Both are intervention tests.",
        "",
        "| File | Starts | YES | Binary | Penalty | Cited | Opposite | Both | Correct | Groups | Bound | Missing at bound | Missing at choice |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The [paired decision](ACTIVATIONS.md#does-a-change-of-wording-expose-a-usable-comparison-inside-the-smaller-files) uses the difference between YES and NO scores. Original chooses from the two words. The next two rules use only the named wording and reverse the verdict when needed. Difference subtracts the two scores and reflected uses the opposite question at a reflected measurement. Each continuation uses the original question. Gains and losses compare with the original two-way decision. Ties count requests. Off tie excludes equality with the threshold.",
        "",
        "| File | Rule | Ties | Binary | Cited | Correct | Groups | Gained | Lost | Binary off tie /192 | Correct off tie /192 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *paired,
        "",
        "Supply the correct initial verdict and let the model finish on its own. Each of the 240 continuations falls in one column. Invalid counts completed replies that could not be read as an answer. The final four columns count the citation fields that matched the evidence.",
        "",
        "| File | Timeout | Invalid | Neither | Card only | Value only | Both |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *citations,
        "",
    ]


def unrelated():
    ready = [k for k in r.ARMS if r.marker(k).is_file()]
    if not ready:
        return []
    study = r.h.f.dataset()
    teacher = r.h.f.teacher(study)
    rows, costs = [], []
    for k in (pack.WIDE, *ready):
        cfg, runs, records = r.checked(k, study)
        hits, unstable, games = ref.card.r.broad.stable(runs, records, study[0][0])
        if k == pack.WIDE:
            baseline = hits
        for task, gold in teacher.items():
            rows.append(
                row(
                    k,
                    task,
                    len(hits[task]),
                    *ref.compare(gold, baseline[task], hits[task]),
                )
            )
        for mode in r.p.ORDERS:
            costs.append(
                row(
                    k,
                    mode,
                    unstable,
                    games,
                    cfg["bytes"],
                    *ref.card.r.broad.r.parallel.cost(records[mode]),
                )
            )
    return [
        "**Reasoning and interactive play after the cut.** Use the same 112 pairs and 24 games on wide Dual and each exported file. Give no credit to unstable paths. Compare with wide Dual on the 120B teacher's successes at 768 tokens.",
        "",
        "| File | Skill | Solved | Teacher | Kept | Missed | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Order | Unstable pairs | Unstable games | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def impacts():
    import dense_budget_outlier as out

    d, native = out.d, out.native
    if not native.marker(d.FULL).exists():
        return []
    rows, summary = [], []
    if out.DONE.exists():
        for name, s in out.checked().items():
            summary.append(
                row(
                    name,
                    s["pairs"],
                    s["harmed"],
                    *(
                        f"{s[x]:.5f}"
                        for x in (
                            "before",
                            "after",
                            "self",
                            "cross",
                            "effective",
                            "leave_min",
                            "leave_max",
                        )
                    ),
                    f"{s['largest_share']:.4f}"
                    if s["largest_share"] is not None
                    else "–",
                )
            )
    labels = [key for key, _, _, _ in d.pairs()]
    expected = [token for _, token in d.checked()]
    prior = {}
    for arm in d.ARMS:
        if not native.marker(arm).is_file():
            continue
        predicted = native.checked(arm)["top"]
        right = {
            i
            for i, (x, y) in enumerate(zip(predicted, expected, strict=True))
            if x == y
        }
        complete = {
            i for i in range(len(labels)) if 2 * i in right and 2 * i + 1 in right
        }
        prior[arm] = complete
        for seed in d.SEEDS:
            ids = {j for j, name in enumerate(labels) if name == seed}
            hit = complete & ids
            counts = []
            for ref_key in (d.FULL, d.PART):
                if ref_key in prior and (
                    ref_key != d.PART
                    or arm in (d.PART, d.ALL, d.MATCH, d.LAST, d.OTHER)
                ):
                    before = prior[ref_key] & ids
                    counts.extend((len(hit - before), len(before - hit)))
                else:
                    counts.extend(("–", "–"))
            rows.append(
                row(arm, seed, sum(j // 2 in ids for j in right), len(hit), *counts)
            )
    conditions = d.conditions()
    return [
        "**A layer 2 intervention.** The [replication](ACTIVATIONS.md#does-group-14-at-layer-2-change-the-next-calculation-step) tests continuation after half the verified work, 96 pairs per seed. Single and alternate remove one group from wide Dual. Partial removes twelve. Last and other then suppress one more group at the final position. All and matched remove the same extra group at every position. Restore checks the original responses.",
        "",
        f"The selected group is {d.FOCUS}. The comparison group is {conditions[d.ALT][0][0]}. Use the selected group for single, last and all. Use its control for alternate, other and matched. Gains and losses use exact pairs versus the named reference.",
        "",
        "| Condition | Seed | Next token /192 | Pairs /96 | Gained vs wide | Lost vs wide | Gained vs partial | Lost vs partial |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *(
            [
                "The [local error decomposition](ACTIVATIONS.md#does-one-group-explain-the-failure-of-the-activation-ranking-to-transfer) fixes all earlier computations. Self and cross sum to the error increase. Effective count is the reciprocal of the sum of squared shares of reference energy. Minimum and maximum omit one pair at a time. Largest share is the maximum contribution to a positive net increase. Fit and check identified the site.",
                "",
                "| Cohort | Pairs | Harmed | Before | After | Self | Cross | Effective | Minimum | Maximum | Largest share |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *summary,
                "",
            ]
            if summary
            else []
        ),
    ]


def expansion():
    import dense_probe_expand as teacher

    if not teacher.DONE.exists():
        return []
    data, stats = teacher.checked()
    return [
        "**Extending the information game.** The [16 fitting boards](ACTIVATIONS.md#how-do-we-expand-the-successful-teacher-pilot) include the four pilot boards. Each has two goals. Require at least 24 qualifying goals to use the expanded teaching signal.",
        "",
        "| Opening | Verified | Blind | Qualified | Complete tables | Goals solved | Both goals | Tokens | Seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        row(
            *(
                stats[k]
                for k in (
                    "opening",
                    "ranked",
                    "blind",
                    "qualified",
                    "tables",
                    "solved",
                    "both",
                )
            ),
            data["tokens"],
            f"{data['seconds']:.2f}",
        ),
        "",
        "Each rule receives one three-way distribution per goal. Rows with the same source yield identical targets.",
        "",
        "| Rule | First matching rule | Equal to enumeration /32 |",
        "|---|---|---:|",
        *(
            row(
                k,
                data["owners"][k],
                sum(
                    x == y
                    for x, y in zip(
                        data["values"][k], data["values"][teacher.EXACT], strict=True
                    )
                ),
            )
            for k in teacher.RULES
        ),
        "",
    ]


def switches():
    import dense_probe_switch as s

    rows, costs, overlap = [], [], []
    seen = {}
    for arm in s.p.ARMS:
        if not s.marker(arm).is_file():
            continue
        cfg, doc, results = s.checked(arm)
        for key, data in doc["trials"].items():
            name = arm if arm != s.p.TEACHER else f"120B {key}"
            costs.append(
                row(
                    name,
                    key if arm != s.p.TEACHER else "first",
                    cfg.get("parameters", "–"),
                    cfg.get("bytes", "–"),
                    f"{sum(doc['buffers'].values()):.2f}" if "buffers" in doc else "–",
                    data["tokens"],
                    f"{data['seconds']:.2f}",
                )
            )
            if arm != s.p.TEACHER and key != "first":
                continue
            out = seen[name] = results[key]
            rows.append(
                row(
                    name,
                    len(out["hits"]),
                    48 - len(out["hits"]) - out["timeout"] - out["malformed"],
                    out["malformed"],
                    out["timeout"],
                    *(out["changed"][role] for role in s.ROLES),
                    *(len(out["pairs"][role]) for role in s.ROLES),
                    len(out["both"]),
                    len(out["complete"]),
                )
            )
    if not rows:
        return []
    for teacher in ("120B 24", "120B 2048"):
        if teacher in seen:
            for name, scores in seen.items():
                if name == teacher or (name == "120B 2048" and teacher == "120B 24"):
                    continue
                for level in ("hits", "both", "complete"):
                    ref, hits = seen[teacher][level], scores[level]
                    overlap.append(
                        row(
                            teacher,
                            name,
                            level,
                            len(ref),
                            len(ref & hits),
                            len(ref - hits),
                            len(hits - ref),
                        )
                    )
    return [
        "**Swapping two bits.** The [opening test](ACTIVATIONS.md#does-the-best-observation-change-after-swapping-two-bits) holds the probe columns fixed. A move is a pair of valid, different actions. The changed goal requires a move and the other goal requires staying. Each pair score requires both choices correct. A set requires both pairs. A family requires both sets before and after complementing the bits.",
        "",
        "| File | Correct /48 | Wrong | Invalid | Timeout | Moves on change /12 | Moves on stay /12 | Change pairs /12 | Stay pairs /12 | Sets /12 | Families /6 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Student replies must repeat in reverse order. Seconds exclude loading. Each student has 24 tokens. Teacher labels include the limit. Hits count individual requests, both counts sets and complete counts families.",
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
        *(
            [
                "| Teacher | File | Level | Reference | Retained | Missed | Added |",
                "|---|---|---|---:|---:|---:|---:|",
                *overlap,
                "",
            ]
            if overlap
            else []
        ),
    ]


def report():
    import dense_action_report
    import dense_copy_report
    import dense_gate_report
    import dense_paired_report as one_pass
    import dense_rebalance_report
    import dense_verdict_complement as complement

    return [
        *profiles(),
        *measures(t.BOUND),
        *openings(),
        *impacts(),
        *expansion(),
        *switches(),
        *complement.report(),
        *one_pass.decisions(),
        *one_pass.positions(),
        *one_pass.origin(),
        *one_pass.starts(),
        *dense_copy_report.report(),
        *dense_gate_report.report(),
        *dense_gate_report.screen(),
        *dense_action_report.report(),
        *measures(t.TRANSFER),
        *unrelated(),
        *dense_rebalance_report.report(),
    ]
