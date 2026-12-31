"""Aggregate held-out one-pass decisions and positional intervention checks."""

import dense_basis_trial as basis
import dense_deliberation_report as prior
import dense_layer_two as site
import dense_paired_trial as pair
from followups import row

t, fit = pair.t, pair.v


def checked_runs(k, panel):
    choices = [(t, fit.f.BASE, "base"), (basis, basis.v.LONG, "fixed")]
    choices.extend((pair, name, name) for name in (*fit.RULES, fit.RESTORE))
    for impl, name, label in choices:
        if impl.marker(k, name, panel).exists():
            yield label, impl.checked(k, name, panel)


def decisions():
    rows, costs, changes, estimates = [], [], [], []
    if not any(fit.marker(k).exists() for k in fit.d.FILES):
        return []
    _, _, teacher = t.b.checked(t.b.TEACHER)
    for k in fit.d.FILES:
        if not fit.marker(k).exists():
            continue
        for key, item in fit.checked(k)["files"].items():
            n, error, guard, change = item["estimate"]
            estimates.append(
                row(
                    k,
                    key,
                    item["disagree"],
                    n,
                    f"{error:.4f}",
                    f"{guard:.5f}",
                    f"{change:.5f}",
                )
            )
        scores = {}
        for arm, (cfg, data, result) in checked_runs(k, t.BOUND):
            scores[arm] = s = result["boundary"]
            costs.extend(prior.expense(k, arm, cfg, data, t.BOUND))
            for label, train in (("fit", True), ("check", False)):

                def take(keys, train=train):
                    return {key for key in keys if (key[0] < 8) == train}

                rows.append(
                    row(
                        k,
                        arm,
                        label,
                        *(
                            len(take(s[key]))
                            for key in ("solved", "grounded", "groups")
                        ),
                    )
                )
                if train or arm == "base":
                    continue
                for control in ("base", "fixed", "pair"):
                    if control not in scores or arm == control:
                        continue
                    for category in ("solved", "groups"):
                        changes.append(
                            row(
                                k,
                                arm,
                                control,
                                category,
                                *prior.compare(
                                    take(teacher["768"][category]),
                                    take(scores[control][category]),
                                    take(s[category]),
                                ),
                            )
                        )
    return [
        "**Learning from two wordings.** The [paired fit](ACTIVATIONS.md#can-a-single-pass-learn-the-confidence-of-a-paired-comparison) uses two Wide Dual responses in training and one normal student prompt in testing. Pair uses both signed margins, affirm only the “at least” margin, reflect a mismatched partner. All three use the deliberating teacher's sign. Unassisted uses the paired margins alone. Fixed uses only the teacher's sign with a constant magnitude. Base uses the unmodified student.",
        "",
        "Disagreements count opposite signs and ties before correction. Estimated hits use one fixed normalization scale on fitting data. Error is the root mean square difference from the fixed teacher margin. Guard is the largest absolute estimated margin change on 96 protected tool histories. Write is the root mean square change to the normalized layer output.",
        "",
        "| File | Rule | Disagreements /160 | Estimated hits /160 | Error | Guard | Write |",
        "|---|---|---:|---:|---:|---:|---:|",
        *estimates,
        "",
        *(
            [
                "After reloading, require the same complete replies in reverse order. Fit uses 160 cases in 40 groups. Check uses 80 cases in 20 groups. The 768-token teacher solved every case. The four check exhibits have appeared in earlier development studies.",
                "",
                "| File | Rule | Split | Correct | Cited | Complete groups |",
                "|---|---|---|---:|---:|---:|",
                *rows,
                "",
                "Overlap on the check exhibits counts the 768-token teacher's successful responses or groups. Gains and losses compare the named rule with its control.",
                "",
                "| File | Rule | Control | Unit | Teacher | Kept | Missed | Gained | Lost |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
                *changes,
                "",
                *prior.cost_table(costs),
            ]
            if rows
            else []
        ),
    ]


def positions():
    if not site.marker(site.REF).is_file():
        return []
    d = site.d
    tasks = d.checked()
    family = [s for s, *_ in d.pairs()]
    full = {}
    rows = []
    for arm, (group, mode) in site.TESTS.items():
        if not site.marker(arm).is_file():
            continue
        top = site.checked(arm)["top"]
        hits = {
            i for i, (v, (_, y)) in enumerate(zip(top, tasks, strict=True)) if v == y
        }
        full[arm] = {i for i in range(d.N // 2) if 2 * i in hits and 2 * i + 1 in hits}
        for seed in d.SEEDS:
            ids = {i for i, s in enumerate(family) if s == seed}
            counts = []
            for key in (site.REF, "all" if group == 0 else "control-all"):
                if mode and key in full:
                    counts.extend(
                        (
                            len(ids & (full[arm] - full[key])),
                            len(ids & (full[key] - full[arm])),
                        )
                    )
                else:
                    counts.extend(("–", "–"))
            rows.append(
                row(
                    arm,
                    seed,
                    sum(j // 2 in ids for j in hits),
                    len(full[arm] & ids),
                    *counts,
                )
            )
    energy = site.energies((site.ROOT / "energy.bin").read_bytes())
    totals = []
    sizes = [d.N, d.N, sum(len(x) - 3 for x, _ in tasks), d.N]
    for j, location in enumerate(("First", "Second", "Interior", "Last")):
        values = energy[j]
        for group in (0, 14):
            start = 256 * group
            part = values[start : start + 256]
            top = max(range(256), key=part.__getitem__)
            totals.append(
                row(
                    location,
                    sizes[j],
                    group,
                    f"{sum(part) / sizes[j]:.5g}",
                    f"{sum(part) / sum(values):.6f}",
                    start + top,
                    f"{part[top] / sum(part):.6f}" if sum(part) else "–",
                )
            )
    return [
        "**Where does the loss start?** The [position test](ACTIVATIONS.md#which-positions-make-layer-2-group-0-indispensable) masks the activation entering the layer 2 down projection. The main group is 0 and the control group is 14. After leaves the first token untouched. Tail preserves the first two. All masks apply only to the indicated positions. Intact and restore use the original weights without masks. All positions must match the corresponding gate edit.",
        "",
        "| Condition | Seed | Next token /192 | Pairs /96 | Gained vs intact | Lost vs intact | Gained vs all | Lost vs all |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Energy sums squared input activations before intervention. Interior excludes the first two and final tokens. Block share compares the group to the entire feed-forward input at those positions. Channel share compares the most energetic channel to its group. Indexing starts at zero.",
        "",
        "| Position | Tokens | Group | Energy per token | Block share | Channel | Channel share |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
    ]


def origin():
    import dense_origin as o

    if not o.marker(o.BASE).is_file():
        return []
    rows = []
    panel = o.inputs()
    family = [a for a, *_ in o.pairs()]
    results = {}
    for name in o.CASES:
        if not o.marker(name).is_file():
            continue
        values = o.checked(name)["top"]
        token = {
            j for j, (a, (_, b)) in enumerate(zip(values, panel, strict=True)) if a == b
        }
        results[name] = {i for i in range(len(family)) if {2 * i, 2 * i + 1} <= token}
        for seed in o.SEEDS:
            ids = {i for i, s in enumerate(family) if s == seed}
            current = results[name] & ids
            base = results[o.BASE] & ids
            rows.append(
                row(
                    name,
                    seed,
                    sum(i // 2 in ids for i in token),
                    len(current),
                    len(current - base),
                    len(base - current),
                )
            )
    return [
        "**Individual channels.** The [new calculations](ACTIVATIONS.md#can-one-weight-row-account-for-the-first-token-effect) use separate seeds from the position test. Row removes channel 0, twin removes 8352, together removes both and near removes 2. Rest removes 1 through 255. Whole removes the full group. Activation, first and after suppress channel 0 everywhere, at the start only and everywhere else, respectively. The all-position result must reproduce row removal. Gains and losses are complete pairs against intact wide Dual.",
        "",
        "| Condition | Seed | Next token /192 | Pairs /96 | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def starts():
    import dense_start as s

    rows, costs = [], []
    if not any(s.marker(k, s.PLAIN).is_file() for k in s.SMALL):
        return []
    wide = s.trial.checked(s.WIDE, t.BOUND)[2]["boundary"]["solved"]
    for k in s.SMALL:
        if not s.marker(k, s.PLAIN).is_file():
            continue
        normal = s.trial.checked(k, t.BOUND)[1]["trials"][t.FIRST]["rows"]
        for arm in s.ARMS:
            if not s.marker(k, arm).is_file():
                continue
            cfg, doc, scores = s.checked(k, arm)
            replies = doc["trials"][t.FIRST]["rows"]
            changed = sum(a != b for a, b in zip(normal, replies, strict=True))
            hits = scores["solved"]
            if arm == s.PLAIN:
                before = hits
            rows.append(
                row(
                    k,
                    arm,
                    changed,
                    sum(
                        text.split()[:1] in (["YES"], ["NO"]) for text, _, _ in replies
                    ),
                    len(scores["answered"]),
                    len(scores["grounded"]),
                    len(hits),
                    len(scores["groups"]),
                    len(hits - before),
                    len(before - hits),
                    len(wide - hits),
                )
            )
            for order, rec in doc["trials"].items():
                costs.append(
                    row(
                        k,
                        arm,
                        order,
                        cfg["parameters"],
                        cfg["bytes"],
                        cfg["extra"],
                        cfg["bytes"] + cfg["extra"],
                        f"{sum(doc['buffers'].values()):.2f}",
                        rec["tokens"],
                        f"{rec['seconds']:.2f}",
                    )
                )
    return [
        "**A stored beginning.** Each [intervention](ACTIVATIONS.md#can-a-fixed-start-state-help-the-220b-exports) leaves all user tokens for the compressed model to process. Plain and restore have no replacement. Own and donor use the recipient and wide states. Layer2 takes only the donor state immediately after block 2. Changed counts replies differing from the ordinary runner, including length. Starts counts replies beginning with YES or NO. Answered pairs have two parseable verdicts across changes to the irrelevant record. Gains and losses count cited answers relative to plain. Missing counts losses from wide Dual.",
        "",
        "| File | Rule | Changed | Starts /240 | Answered /120 | Cited /240 | Correct /240 | Groups /60 | Gained | Lost | Missing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Bytes include the model and adapter. Stored counts the residual file separately. Buffers cover native model, adapter, KV and compute allocations. The observer also reserves 307,200 host bytes for states, including on controls. Time covers generation after loading and includes the intervention.",
        "",
        "| File | Rule | Order | Parameters | Bytes | Stored | Total bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]
