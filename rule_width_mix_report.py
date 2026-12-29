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
