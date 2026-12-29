"""Aggregate causal effects, frozen predictions and realized outcomes by skill."""

from statistics import fmean

import rule_width_files as files
from followups import row

mix = files.mix


def matched(rows, reference):
    if len(rows) != len(reference):
        raise ValueError("Unmatched decisions")
    hits = {j for j, v in enumerate(rows) if v[1]}
    old = {j for j, v in enumerate(reference) if v[1]}
    return [len(hits), len(hits & old), len(old - hits), len(hits - old)]


def delta(before, after, skills):
    return fmean(
        fmean(v[0] - u[0] for u, v in zip(before[k], after[k], strict=True))
        for k in skills
    )


def projection_rows(study, plans):
    rows = []
    for size, (a, b) in mix.ENDS.items():
        high, low = study[size]["scans"]
        before = mix.group(high["base"])
        end = mix.group(low["base"])
        for i in mix.different(plans[a], plans[b]):
            forward = mix.group(high["changes"][str(i)])
            reverse = mix.group(low["changes"][str(i)])
            vals = []
            for skills in (
                ("Products",),
                tuple(mix.PATHS)[:5],
                ("Reading",),
                mix.b.SKILLS[2:],
            ):
                vals.extend(
                    f"{v:+.3f}"
                    for v in (
                        delta(before, forward, skills),
                        delta(reverse, end, skills),
                    )
                )
            rows.append(row(size, i, plans[a][i], plans[b][i], *vals))
    return rows


def predicted(study, plans):
    rows = []
    for name in files.ARMS:
        choice = files.selection(study, name)
        size = name.split("-")[1]
        high = plans[mix.ENDS[size][0]]
        sites = mix.different(high, choice["layout"])
        scores = mix.score(mix.group(choice["predicted"]), mix.group(study[mix.WIDE]))
        rows.append(
            row(name, ", ".join(map(str, sites)), *(f"{v:.3f}" for v in scores))
        )
    return rows


def stability(changes):
    """Compare identical item-level interventions across four different contexts."""
    if len(changes) != 4 or not changes[0]:
        raise ValueError("Need all four backgrounds")
    by_case = list(zip(*changes, strict=True))
    return [
        len(by_case),
        *(f"{fmean(v):+.3f}" for v in changes),
        sum(min(v) > 0 for v in by_case),
        sum(max(v) < 0 for v in by_case),
        sum(min(v) < 0 < max(v) for v in by_case),
        sum((min(v) == 0 or max(v) == 0) for v in by_case),
    ]


def reversals(gaps, decisions):
    """Measure sensitivity to tiny effects and to changes of the winner."""
    if len(gaps) != 4 or len(decisions) != 4:
        raise ValueError("Missing reversals")
    rows = list(zip(zip(*gaps, strict=True), zip(*decisions, strict=True), strict=True))
    return [
        sum(min(v) <= -0.5 and max(v) >= 0.5 for v, _ in rows),
        sum(any(d) for _, d in rows),
        sum(sum(v != 0 for v in d) >= 2 for _, d in rows),
        sum(sum(v > 0 for v in d) >= 2 and min(d) >= 0 for _, d in rows),
        sum(sum(v < 0 for v in d) >= 2 and max(d) <= 0 for _, d in rows),
        sum(min(d) < 0 < max(d) for _, d in rows),
    ]


def restoration(study, plans, replication=False):
    """At shared sites orient both directions as full width minus the same cut."""
    common = set.intersection(
        *(set(mix.different(plans[x], plans[y])) for x, y in mix.ENDS.values())
    )
    if len(common) != 6:
        raise ValueError("Different overlap of edited layers")
    cells = []
    skills = {
        "Products": ("Products",),
        "Database": ("Card", "Other", "Relevant"),
        "Web": ("Web", "Mismatch"),
        "Reading": ("Reading",),
        "Reasoning": mix.b.SKILLS[2:],
    }
    for i in sorted(common):
        changes = {k: [] for k in skills}
        decisions = {k: [] for k in skills}
        for budget, arms in mix.ENDS.items():
            if sorted(plans[k][i] for k in arms) != [0, 18]:
                raise ValueError("Different number of channel groups")
            for arm, scan in zip(arms, study[budget]["scans"], strict=True):
                base = mix.group(scan["base"])
                other = mix.group(scan["changes"][str(i)])
                wide, short = (base, other) if plans[arm][i] == 0 else (other, base)
                for k, subset in skills.items():
                    pairs = [
                        (a, b)
                        for name in subset
                        for a, b in zip(wide[name], short[name], strict=True)
                    ]
                    changes[k].append([a[0] - b[0] for a, b in pairs])
                    decisions[k].append([int(a[1]) - int(b[1]) for a, b in pairs])
        for k, values in changes.items():
            cells.append(
                row(i, k, *stability(values), *reversals(values, decisions[k]))
            )
    heading = (
        "### Did the six restoration effects repeat on Check?"
        if replication
        else "### Does restoring the same channels help in all four layouts?"
    )
    sample = (
        "The [replication](ACTIVATIONS.md#does-restoring-a-particular-layer-help-on-the-next-set-of-problems) tests the earlier layer 7 reading and layer 20 multiplication predictions on Check."
        if replication
        else "The sample is Selection."
    )
    return [
        heading,
        "",
        "Six layers permit the same intervention everywhere. At each, compare the full projection with the one missing 18 channel groups, holding every other layer fixed. The four signed means give the change in the weakest required token margin in logits, always full minus cut. Positive values favor restoration. The single interventions can change storage. Only the combined files control total bytes.",
        "",
        f"{sample} For each case compare the signs across the four backgrounds. Helps and Hurts require the same strict direction all four times. Flips requires both directions on that case. Ties covers the remaining cases with at least one zero. Database combines the three paths starting with a database request and Web combines two starting with an archive request. Reasoning uses supplied prefixes. These are repeated measurements within one student.",
        "",
        "Large flips require a change of at least 0.5 logits in each direction, an exploratory sensitivity check. Changed requires the entire response to pass with one width and fail with the other in at least one background. Repeated requires a change in at least two backgrounds. Gains and Losses partition the repeated changes that share a direction. Both ways requires restoration to turn failure into success in one background and success into failure in another. All responses use the correct preceding tokens.",
        "",
        "| Layer | Task | Cases | Depth High | Depth Low | Half High | Half Low | Helps | Hurts | Flips | Ties | Large flips | Changed | Repeated | Gains | Losses | Both ways |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *cells,
        "",
    ]


def deployment_rows(study, data):
    costs = []
    scores = []
    skill = []
    for name in files.ARMS:
        rec = data["files"][name]
        costs.append(
            row(name, *(f"{rec[k]:,}" for k in ("parameters", "bytes", "adapter")))
        )
    for stage in mix.m.STAGES:
        wide = mix.group(data["controls"][mix.WIDE][stage])
        for name in (*data["controls"], *files.ARMS):
            record = (
                data["files"][name]["tests"]
                if name in files.ARMS
                else data["controls"][name]
            )
            actual = mix.group(record[stage])
            estimates = None
            if stage == "selection" and name in files.ARMS:
                estimates = mix.group(files.selection(study, name)["predicted"])
            values = mix.score(actual, wide)
            scores.append(row(stage, name, *(f"{v:.3f}" for v in values)))
            for k, cases in actual.items():
                forecast = ["—"] * 3
                if estimates is not None:
                    _, same, lost, added = matched(cases, estimates[k])
                    forecast = [same + lost, lost, added]
                skill.append(
                    row(stage, name, k, len(cases), *matched(cases, wide[k]), *forecast)
                )
    return costs, scores, skill


def report():
    if not mix.DONE.is_file():
        return []
    study = mix.checked()
    plans = mix.old.records()["layouts"]
    out = [
        "### Which width combinations did the individual interventions predict?",
        "",
        "The [two-endpoint study](ACTIVATIONS.md#can-single-layer-interventions-reconcile-the-arithmetic-and-search-results) changes the output of one feed-forward layer at a time. The other projection receives the same input. The first product and first missing-card batches also check each activation against a direct change of weights.",
        "",
        "Depth has 12 possible arrangements and Half has 1,440, including the two endpoints in each. The two predictions for each budget start from the same High layout. The random control changes the same number of sites as the ranked choice. The predicted scores use only Selection. Minimum and Mean measure the fraction of the wider student's original successes retained across skills. Solved averages success rates and Gap averages the worst token margin in each case. Both are averaged equally over skills.",
        "",
        "| File | Layers changed from High | Minimum | Mean | Solved | Gap |",
        "|---|---|---:|---:|---:|---:|",
        *predicted(study, plans),
        "",
        "High and Low give groups removed from the layer. Each effect is the mean change in the weakest required token gap when going from High to Low at that layer. Start applies that change at High. End measures the same direction at Low by undoing the reverse intervention. A change of sign indicates dependence on the other layers. Lookup averages five paths. Reasoning averages four categories with supplied work.",
        "",
        "| Size | Layer | High | Low | Product start | End | Lookup start | End | Reading start | End | Reasoning start | End |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *projection_rows(study, plans),
        "",
        *restoration(study, plans),
    ]
    if not files.DONE.is_file():
        return out
    costs, scores, skill = deployment_rows(study, files.records())
    return out + [
        "### Did the reloaded combinations match the predictions?",
        "",
        "Each file matched a new assembly at every measured response. Parameters and total bytes include the adapter. The independent trials below measure generation and runtime costs separately.",
        "",
        "| File | Parameters | Total bytes | Adapter bytes |",
        "|---|---:|---:|---:|",
        *costs,
        "",
        "The columns use the same retention and success measures as the predictions above. Check was withheld from choice. Both splits are diagnostics on familiar task families.",
        "",
        "| Split | File | Minimum | Mean | Solved | Gap |",
        "|---|---|---:|---:|---:|---:|",
        *scores,
        "",
        "Every required token must win given the correct prefix, including stop. Products require both answers. Card and Other start with a database request. Web and Mismatch start with the archive. Other and Mismatch include an unrelated measurement. Relevant needs a card only. Each lookup requires all commands and the verdict. Reading supplies all evidence. Kept, Lost and New refer to During. Forecast counts predicted successes on Selection. Missed and Extra compare the observed and predicted sets on those same cases.",
        "",
        "| Split | File | Skill | Cases | Solved | Kept | Lost | New | Forecast | Missed | Extra |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *skill,
        "",
    ]
