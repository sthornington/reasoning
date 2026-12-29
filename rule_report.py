"""Aggregate rule intervention and deployment checks with whole-family comparisons."""

import random
from collections import Counter
from math import comb
from statistics import mean

import rule_direct as direct
import rule_fit as fit
import rule_sites as s
import rule_split as reduced
from followups import row

r = s.r


def estimate(panel, groups, draws=2000):
    effects = {}
    n = len(panel["base"]) // 8
    for sites in groups:
        for site in sites:
            a, b, c = panel["layers"][str(site)]
            effects[site] = [
                [
                    [
                        sum(c[j] - x[j] for j in range(start, start + 4)) / 4
                        for start in range(offset, len(c), 8)
                    ]
                    for x in (a, b)
                ]
                for offset in (0, 4)
            ]

    def calc(indices):
        def one(site):
            return sum(
                min(sum(arr[i] for i in sample) for arr in task)
                for task, sample in zip(effects[site], indices, strict=True)
            ) / (2 * n)

        return [sum(one(i) for i in sites) / len(sites) for sites in groups]

    a, b = calc([range(n), range(n)])
    for value, sites in zip([a, b], groups, strict=True):
        if abs(value - mean(s.score(panel["layers"][str(i)]) for i in sites)) > 1e-6:
            raise ValueError("Intervention aggregation changed")
    rng = random.Random(845182)
    changes = []
    for _ in range(draws):
        hi, lo = calc([rng.choices(range(n), k=n) for _ in (0, 1)])
        changes.append(hi - lo)
    changes.sort()
    return a, b, a - b, changes[draws // 40], changes[-1 - draws // 40]


def maps(data):
    groups = s.select(data["discovery"])
    summaries = []
    layers = []
    for k, panel in data.items():
        label = {
            "discovery": "3.22B discovery",
            r.INTACT: "3.22B repeat",
            r.BASE: "2.69B repeat",
        }[k]
        vals = estimate(panel, groups)
        summaries.append(
            row(
                label,
                *(f"{v:+.5f}" for v in vals[:3]),
                "–" if k == "discovery" else f"{vals[3]:+.5f} to {vals[4]:+.5f}",
            )
        )
        for group, sites in zip(("Selected", "Quiet"), groups, strict=True):
            for i in sites:
                eff = panel["layers"][str(i)]
                values = [v for domain in r.DOMAINS for v in s.effects(eff, domain)] + [
                    s.score(eff)
                ]
                layers.append(row(label, group, i, *(f"{v:+.5f}" for v in values)))
    return summaries, layers


def pair_outcome(first, second, a, b):
    """Compare two answers under opposite rules with identical clues."""
    if not first or not second:
        return "missing"
    if first == second:
        return "shortcut" if first == b else "opposite" if first == a else "other"
    if (first, second) == (a, b):
        return "right"
    if (first, second) == (b, a):
        return "reversed"
    return "changed"


def scored(qs, data, hits, domain):
    wins = set()
    groups = set()
    constant = 0
    pairs = dict.fromkeys(
        ("right", "reversed", "shortcut", "opposite", "other", "changed", "missing"), 0
    )
    both = other = stable = shortcut = total = answered = 0
    for j in range(0, len(qs), 4):
        group = qs[j : j + 4]
        if group[0].domain != domain:
            continue
        truth = [q.answer.casefold() for q in group]
        target = [q.uid for q in group]
        rows = data["rows"][j : j + 4]
        guesses = [v["pred"].strip().casefold() if v["done"] else "" for v in rows]
        if (
            len(rows) != 4
            or [v["uid"] for v in rows] != target
            or truth[0] != truth[3]
            or truth[1] != truth[2]
            or truth[0] == truth[1]
        ):
            raise ValueError("Wrong reversal group")
        ok = [bool(hits[uid]) for uid in target]
        if ok != [a == b for a, b in zip(truth, guesses, strict=True)]:
            raise ValueError("Different scoring")
        wins.update(uid for uid, hit in zip(target, ok, strict=True) if hit)
        if all(ok):
            groups.add(target[0])
        if len(set(guesses)) == 1 and guesses[0]:
            constant += 1
        for pos in (0, 2):
            pairs[pair_outcome(*guesses[pos : pos + 2], *truth[pos : pos + 2])] += 1
        both += sum(ok[i] and ok[i + 1] for i in (0, 2))
        other += sum(ok[i] and ok[i + 2] for i in (0, 1))
        stable += sum(
            guesses[i] == guesses[i ^ 3] and guesses[i] in truth for i in (0, 1)
        )
        shortcut += sum(guesses[i] == truth[i ^ 1] for i in (0, 2))
        total += 1
        answered += sum(v["done"] for v in rows)
    if pairs["right"] != both or sum(pairs.values()) != 2 * total:
        raise ValueError("Unaligned paired decisions")
    return {
        "patterns": list(pairs.values()),
        "constant": constant,
        "hits": wins,
        "groups": groups,
        "scores": [answered, len(wins), both, other, stable, len(groups), shortcut],
        "n": total,
    }


def retained(ref, base, trial):
    return [
        len(ref),
        len(trial & ref),
        len(ref - trial),
        len((trial - base) & ref),
        len((base - trial) & ref),
    ]


def paired(teacher, control, edit):
    def contrast(field):
        reference = teacher[field]
        a = control[field] & reference
        b = edit[field] & reference
        return len(a & b), len(b - a), len(a - b)

    _, gains, losses = contrast("hits")
    shared, up, down = contrast("groups")
    n = up + down
    probability = None
    if n:
        tail = sum(comb(n, i) for i in range(min(up, down) + 1))
        probability = min(1.0, 2 * tail / (2**n))
    return gains, losses, len(teacher["groups"]), shared, up, down, probability


def head_to_head(budget, results):
    for edit, alternatives in (
        ("rule-selected", r.FILES),
        ("rule-work-bare", (*r.PROCESS, "rule-balanced")),
        ("rule-remeasure", ("rule-work-bare", "rule-remeasure-flip", "rule-reuse")),
        ("rule-reuse", ("rule-work-bare", "rule-reuse-flip")),
        ("track-24-gatedone", r.PRODUCT),
        ("track-24-factorboth", ("track-24-gatedone", *r.FACTORS)),
        ("track-24-factorclue", ("track-24-factorgate",)),
        ("track-24-invartied", ("track-24-factorboth", *r.INVARIANT)),
        ("track-24-cluedouble", ("track-24-signedminus", "track-24-cluehalf")),
        ("track-24-signedminus", ("track-24-factorboth", "track-24-signedplus")),
        (reduced.KEEP, (reduced.PARENT, reduced.REST, reduced.SVD)),
        ("rule-balanced", (reduced.PARENT, "rule-skewed")),
        (
            "rule-search",
            (reduced.PARENT, "rule-neutral", "rule-energy", "rule-search-flip"),
        ),
        ("rule-command", (reduced.PARENT, "rule-search", "rule-command-flip")),
    ):
        if edit not in results:
            continue
        for control in (r.BASE, *alternatives):
            if control == edit or control not in results:
                continue
            for domain in r.DOMAINS:
                *counts, p = paired(
                    results["teacher"][domain],
                    results[control][domain],
                    results[edit][domain],
                )
                yield row(
                    budget,
                    r.MODELS[edit],
                    r.MODELS[control],
                    domain,
                    *counts,
                    "–" if p is None else f"{p:.4f}",
                )


def budget_overlap(long, short, recipient, trial):
    """Include correct direct answers the stronger reference happened to miss."""
    assisted = long - short
    return [
        len(long),
        len(trial & long),
        len(long - trial),
        len(trial - long),
        len(trial & long & short),
        len(assisted),
        len(assisted & trial),
        len((trial - recipient) & assisted) if recipient is not None else "–",
        len((recipient - trial) & assisted) if recipient is not None else "–",
    ]


def strong_reference(short, long):
    if "teacher" not in short or "teacher" not in long:
        return
    for key, entries in short.items():
        for task in r.DOMAINS:
            for field, label in (("hits", "Answers"), ("groups", "Families")):
                ref = long["teacher"][task][field]
                direct_ref = short["teacher"][task][field]
                base = (
                    short[r.BASE][task][field]
                    if r.BASE in short and key != "teacher"
                    else None
                )
                yield row(
                    r.MODELS[key],
                    task,
                    label,
                    *budget_overlap(ref, direct_ref, base, entries[task][field]),
                )


def duration(data, task):
    calls = [item for _, batch in data["calls"] for item in batch]
    rows = [
        (state, rec)
        for rec, (n, state) in zip(data["rows"], calls, strict=True)
        if rec["domain"] == task and n == rec["length"]
    ]
    if len(rows) != 4 * r.SIZES["eval"]:
        raise ValueError("Unaligned working times")
    values = []
    for name in ("native", "closed", "limit", "early"):
        group = [v for mode, v in rows if mode == name]
        values.append(
            f"{sum(v['correct'] for v in group)}/{len(group)}" if group else "–"
        )
    return [
        sum(v["length"] for _, v in rows),
        sum(not v["done"] for _, v in rows),
        *values,
    ]


def family_changes(strata):
    """Exact distribution of a stratified paired bootstrap for net counts."""
    if not strata or not all(strata):
        raise ValueError("Missing family stratum")
    ways = Counter({0: 1})
    delta = []
    for group in strata:
        counts = Counter(group)
        delta.extend(group)
        for _ in group:
            updated = Counter()
            for x, n in ways.items():
                for y, m in counts.items():
                    updated[x + y] += n * m
            ways = updated

    def percentile(numerator):
        total = sum(ways.values())
        accumulated = 0
        for value, count in sorted(ways.items()):
            accumulated += count
            if accumulated * 40 >= numerator * total:
                return value

    return [
        sum(delta),
        sum(x > 0 for x in delta),
        sum(x < 0 for x in delta),
        percentile(1),
        percentile(39),
    ]


def across_families(qs, results):
    if "teacher" not in results or r.BASE not in results:
        return
    matched = {
        "rule-reflect-eight": "rule-input-eight",
        "rule-reflect-four": "rule-input-four",
        "rule-input-eight": "rule-repair-eight",
        "rule-input-four": "rule-repair-four",
        "rule-repair-flip": "rule-repair-eight",
        "rule-repair-smallflip": "rule-repair-four",
        "rule-remeasure-flip": "rule-remeasure",
        "rule-reuse-flip": "rule-reuse",
        "rule-blend-avg": "rule-blend",
        "rule-blend-smallmean": "rule-blend-four",
    }
    for control in (r.BASE, reduced.PARENT, "rule-work-bare", *matched):
        if control not in results:
            continue
        for key, trial in results.items():
            if key in ("teacher", control) or (control != r.BASE and key not in r.ALL):
                continue
            if (
                control == "rule-work-bare"
                and key not in r.REUSE
                and key not in r.NULL
                and key not in r.rm.SUBSET
                and key not in r.rm.REPAIR
            ):
                continue
            if control in matched and matched[control] != key:
                continue
            strata = []
            gained = lost = kept = 0
            for domain in r.DOMAINS:
                ref = results["teacher"][domain]["hits"]
                previous = results[control][domain]["hits"] & ref
                now = trial[domain]["hits"] & ref
                gained += len(now - previous)
                lost += len(previous - now)
                kept += len(now)
                strata.append(
                    [
                        sum(
                            int(q.uid in now) - int(q.uid in previous)
                            for q in qs[i : i + 4]
                        )
                        for i in range(0, len(qs), 4)
                        if qs[i].domain == domain
                    ]
                )
            net, up, down, low, high = family_changes(strata)
            if net != gained - lost or any(len(v) != r.SIZES["eval"] for v in strata):
                raise ValueError("Misaligned family totals")
            yield row(
                r.MODELS[key],
                r.MODELS[control],
                kept,
                gained,
                lost,
                net,
                up,
                down,
                f"{low:+d} to {high:+d}",
            )


def deployments():
    details = []
    comparisons = []
    contrasts = []
    costs = []
    panels = {}
    patterns, timing = [], []
    qs = r.validate_cases()["eval"]
    for budget, source in [(direct.LIMIT, direct), (r.live.BUDGET, r)]:
        if not source.marker("teacher").exists():
            continue
        results = {}
        panels[budget] = results
        for key, label in r.MODELS.items():
            if not source.marker(key).exists():
                continue
            data, hits = source.checked(key)
            results[key] = {}
            for domain in r.DOMAINS:
                value = scored(qs, data, hits, domain)
                if value["n"] != r.SIZES["eval"]:
                    raise ValueError("Wrong test count")
                results[key][domain] = value
                details.append(row(budget, label, domain, *value["scores"]))
                patterns.append(
                    row(budget, label, domain, *value["patterns"], value["constant"])
                )
                if source == r:
                    timing.append(row(label, domain, *duration(data, domain)))
            seconds = (
                data["seconds"]
                if source == direct
                else sum(call[0] for call in data["calls"])
            )
            costs.append(
                row(
                    budget,
                    label,
                    sum(v["length"] for v in data["rows"]),
                    f"{seconds:.1f}",
                    f"{sum(data['buffers'].values()):,.1f}" if data["buffers"] else "–",
                )
            )
        if r.BASE not in results:
            continue
        contrasts.extend(head_to_head(budget, results))
        for k, trial in results.items():
            if k == "teacher":
                continue
            for domain in r.DOMAINS:

                def compare(field, domain=domain, trial=trial, results=results):
                    return retained(
                        results["teacher"][domain][field],
                        results[r.BASE][domain][field],
                        trial[domain][field],
                    )

                comparisons.append(
                    row(
                        budget,
                        r.MODELS[k],
                        domain,
                        *compare("hits"),
                        *compare("groups"),
                    )
                )
    coverage = list(
        strong_reference(panels.get(direct.LIMIT, {}), panels.get(r.live.BUDGET, {}))
    )
    families = list(across_families(qs, panels.get(r.live.BUDGET, {})))
    return (
        details,
        comparisons,
        contrasts,
        costs,
        coverage,
        patterns,
        timing,
        families,
        panels.get(r.live.BUDGET, {}),
    )


def report():
    if not s.DONE.exists():
        return []
    import rule_baseline
    import rule_cross
    import rule_cross_summary
    import rule_null
    import rule_rank_report
    import rule_repair_report
    import rule_reuse
    import rule_subset_report
    import rule_work

    summaries, layers = maps(s.checked())
    lines = [
        "### Which layers distinguish a rule reversal from an equivalent request?",
        "",
        "The [frozen test](ACTIVATIONS.md#can-the-student-follow-a-rule-that-conflicts-with-its-usual-answer) uses 12 families per task for discovery and another 12 per task for replication. Each family contains four versions. In logic, the first change asks for three true statements instead of one. The second negates all four statements. In the letter task, the first change exchanges the labels middle and tail. The second exchanges their extraction instructions. Either change reverses the answer. Both together preserve it.",
        "",
        "For each version we supply only the answer prefix shared by the two alternatives. We copy one feed-forward output at the position that predicts the first distinguishing token. The margin is the correct token logit minus the alternative. Each reversal effect is the margin after the same-answer exchange minus the margin after that reversal. This is a forced comparison between two tokens. It cannot establish that a deployed model will answer the question correctly.",
        "",
        "For each task we average each reversal effect across questions and keep the smaller of the two means. The layer score averages these two task scores. We selected the highest score and a remaining score nearest zero in each depth range. Each group score averages four separate interventions. The interval resamples whole families within each task 2,000 times, recomputing the minimum each time. We do not infer an interval on the data used for selection.",
        "",
        "| Panel | Selected | Quiet | Difference | Paired 95% interval |",
        "|---|---:|---:|---:|---:|",
        *summaries,
        "",
        "| Panel | Group | Layer | Count | Negate | Labels | Extraction | Score |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *layers,
        "",
    ]
    if r.marker("teacher", "train").exists():
        rec, hits = r.checked("teacher", "train")
        lines += [
            "The separate training set contains 40 opposing pairs per task. Only pairs with two correct teacher answers enter the fit. The [reversed control](ACTIVATIONS.md#how-will-the-layer-ranking-be-turned-into-a-weight-change) exchanges these two answers.",
            "",
            "| Training task | Answers /80 | Eligible pairs /40 | Full groups /20 |",
            "|---|---:|---:|---:|",
        ]
        for domain in r.DOMAINS:
            vals = scored(r.panels()["train"], rec, hits, domain)["scores"]
            lines.append(row(domain, vals[1], vals[2], vals[5]))
        lines.append("")
    trained = {k: fit.checked(k) for k in r.TRAINED if fit.marker(k).exists()}
    if trained:
        info = s.c.w.checked(r.BASE)
        lines += [
            f"The recipient has {info['parameters']:,} parameters in {info['bytes']:,} bytes. Each adapter was reloaded and compared on training prompts. Loss averages the first or last six steps. These batches differ.",
            "",
            "| Adapter | Layers | Added parameters | Added bytes | Steps | Initial loss | Final loss |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for k, meta in trained.items():
            ls = meta["losses"]
            lines.append(
                row(
                    r.TRAINED[k],
                    ", ".join(map(str, meta["layers"])),
                    f"{meta['adapter_parameters']:,}",
                    f"{meta['bytes']:,}",
                    len(ls),
                    f"{mean(ls[:6]):.4f}",
                    f"{mean(ls[-6:]):.4f}",
                )
            )
        lines.append("")
    if reduced.DONE.exists():
        partition = reduced.checked()
        lines += [
            "### Can four directions carry the rule and clue interaction?",
            "",
            "Each [projection](ACTIVATIONS.md#can-we-keep-the-interaction-between-rule-and-clues-in-half-the-adapter) halves the rank at the four selected sites. Interaction keeps the directions capturing the largest response to jointly changing the rule and clues. Complement keeps the discarded directions. SVD maximizes the weight energy retained at each site. The 2.69B base file stays unchanged.",
            "",
            "| Adapter | Rank | Added parameters | Added bytes |",
            "|---|---:|---:|---:|",
        ]
        for k, info in {
            reduced.PARENT: trained[reduced.PARENT],
            **partition["files"],
        }.items():
            lines.append(
                row(
                    r.ADAPTERS[k],
                    info["rank"],
                    f"{info['adapter_parameters']:,}",
                    f"{info['bytes']:,}",
                )
            )
        lines += [
            "",
            "Shares use squared norms on complete training families before rounding, with equal weight for each task. Reconstruction error compares the sum of both rounded complementary updates to the original rank-eight update using relative Frobenius norm. This concerns adapter weights only. The separate answer tests measure whether those directions are useful.",
            "",
            "| Layer | Interaction kept by interaction fit | By SVD | Weight kept by interaction fit | By SVD | Reconstruction error |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for layer in partition["layers"]:
            parts = layer["energy"]
            lines.append(
                row(
                    layer["site"],
                    *(
                        f"{parts[k][i]:.2%}"
                        for i in (0, 1)
                        for k in (reduced.KEEP, reduced.SVD)
                    ),
                    f"{layer['error']:.4%}",
                )
            )
        lines.append("")
    (
        tests,
        comparisons,
        contrasts,
        costs,
        coverage,
        patterns,
        timing,
        families,
        deliberating,
    ) = deployments()
    if tests:
        lines += [
            "The evaluation uses another 12 families per task. The 24-token run gives no deliberation. The 768-token run allows deliberation, with a reserved final answer for the students. Neither run receives an answer prefix or candidates. First and Second count pairs with both answers correct for each reversal. Stable counts unchanged answers matching either candidate under the double change, including consistent errors. Whole requires all four correct. Shortcut counts answers choosing the maximum when asked for one true statement or following clue order when it is incorrect.",
            "",
            "| Tokens | File | Skill | Finished /48 | Correct /48 | First /24 | Second /24 | Stable /24 | Whole /12 | Shortcut /24 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *tests,
            "",
        ]
    if comparisons:
        lines += [
            "Kept and missed refer to that budget's teacher successes. Gains and losses compare the student with the four-projection recipient on those same successes.",
            "",
            "| Tokens | File | Skill | Teacher answers | Kept | Missed | Gained | Lost | Teacher groups | Kept | Missed | Gained | Lost |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
    if contrasts:
        lines += [
            "### Does each rule edit outperform its controls on the same teacher successes?",
            "",
            "Gains count teacher successes kept only by the edit. Losses count those kept only by the control. The last five columns concern whole families where the teacher solved all four versions. Both requires both students to solve all four. The [paired sign test](ACTIVATIONS.md#how-will-we-compare-each-edit-with-its-controls) uses only families gained or lost. The two-sided probabilities are unadjusted for multiple comparisons. A dash means no discordant families. Agreement can include shared failures.",
            "",
            "| Tokens | Edit | Control | Task | Answers gained | Answers lost | Teacher families | Both | Gained | Lost | Exact p |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *contrasts,
            "",
        ]
    if costs:
        lines += [
            "| Budget | File | Generated tokens | Batched seconds | Student buffers MiB |",
            "|---:|---|---:|---:|---:|",
            *costs,
            "",
        ]
    if patterns:
        lines += [
            "### Does changing the instruction change both answers correctly?",
            "",
            "These exploratory counts use actual answers on 24 pairs with fixed clues per task. Reversed gives both answers in the wrong order. Shortcut repeats the maximum-count name or the letters in clue order. Opposite repeats the other candidate. Same other repeats a different answer. Changed other gives two different answers including at least one outside the pair. Missing includes an absent or unfinished response. Those counts partition the 24 pairs. The last column separately counts families with one identical nonempty answer across all four versions.",
            "",
            "| Tokens | File | Task | Both right | Reversed | Shortcut | Opposite | Same other | Changed other | Missing | Constant /12 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *patterns,
            "",
        ]
    if timing:
        lines += [
            "The 768-token runs record how work ended for each question. Each fraction counts correct answers among questions in that category. Native covers the teacher. Closed means the student ended its reasoning voluntarily. Limit means it reached the cut for reserving answer space. Early means it emitted an end token before closing the reasoning section. The latter two use a forced transition to a final answer. Unfinished counts missing completion after any transition. Different problems can reach different stopping states, so these comparisons cannot isolate the effect of a longer limit.",
            "",
            "| File | Task | Tokens used | Unfinished | Native | Closed | Limit | Early |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *timing,
            "",
        ]
    if coverage:
        lines += [
            "### Can a direct answer recover what the teacher solved with deliberation?",
            "",
            "The direct teacher solved zero complete families, so comparisons restricted to those families have no observations. The [additional comparison](ACTIVATIONS.md#how-much-of-the-deliberating-teacher-survives-a-direct-answer) uses the deliberating teacher as a fixed reference for all direct runs. Every row has a 24-token answer limit. The reference has 768 tokens and thinking enabled. Neither the generation mode nor the budget is held constant between them.",
            "",
            "Kept and Missed count reference successes. Extra counts correct direct responses the reference missed. Shared counts responses solved by both teacher modes and the listed file. Long only counts problems solved by the teacher only with deliberation. Recovered is the subset of these solved by the direct file. Gains and losses compare this subset with the unedited recipient. Dashes mark absent comparisons.",
            "",
            "| Direct file | Task | Unit | Reference | Kept | Missed | Extra | Shared | Long only | Recovered | Gained | Lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *coverage,
            "",
        ]
    if families:
        lines += [
            "### How sensitive are the gains to which puzzles we sampled?",
            "",
            "At 768 tokens, Kept counts successes shared with the teacher. Gains and losses compare the same teacher successes against the specified control. Higher and Lower count families gaining or losing at least one success on balance. The 95% interval is for the net count. It resamples twelve logic and twelve letter families with replacement, keeping all four questions in each family together and using identical draws for both files. We compute the full discrete bootstrap distribution. This exploratory interval excludes variation from training seeds and the choice of benchmark.",
            "",
            "| File | Control | Kept /92 | Gained | Lost | Net | Higher /24 | Lower /24 | 95% interval |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
            *families,
            "",
        ]
    return (
        lines
        + rule_work.report()
        + rule_reuse.report()
        + rule_null.report()
        + rule_cross.report()
        + rule_baseline.report()
        + rule_cross.report(rule_cross.FOURTEEN)
        + rule_cross_summary.compare()
        + rule_rank_report.report()
        + rule_repair_report.report(deliberating)
        + rule_subset_report.report()
    )
