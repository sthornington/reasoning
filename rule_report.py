"""Aggregate rule intervention and deployment checks with whole-family comparisons."""

import random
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


def scored(qs, data, hits, domain):
    wins = set()
    groups = set()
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
        both += sum(ok[i] and ok[i + 1] for i in (0, 2))
        other += sum(ok[i] and ok[i + 2] for i in (0, 1))
        stable += sum(
            guesses[i] == guesses[i ^ 3] and guesses[i] in truth for i in (0, 1)
        )
        shortcut += sum(guesses[i] == truth[i ^ 1] for i in (0, 2))
        total += 1
        answered += sum(v["done"] for v in rows)
    return {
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
        ("track-24-gatedone", r.PHYSICAL),
        (reduced.KEEP, (reduced.PARENT, reduced.REST, reduced.SVD)),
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


def deployments():
    details = []
    comparisons = []
    contrasts = []
    costs = []
    panels = {}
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
    return details, comparisons, contrasts, costs, coverage


def report():
    if not s.DONE.exists():
        return []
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
    trained = {k: fit.checked(k) for k in r.FILES if fit.marker(k).exists()}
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
                    r.FILES[k],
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
    tests, comparisons, contrasts, costs, coverage = deployments()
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
    return lines
