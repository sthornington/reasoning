"""Count the exact successes that either parent loses after combining edits."""

import rule_bridge_report as transfer
import rule_compose_trial as trial
from followups import row

g, test, mix = trial.general, trial.test, trial.mix
PARENTS = ("raw", "matched", mix.TOOL, mix.BOTH)


def union_scores(sets, teacher):
    raw, logic, search, combined = [sets[k] for k in PARENTS]
    desired = logic | search
    items = [
        len(raw),
        len(logic),
        len(search),
        len(desired),
        len(combined),
        len(logic - combined),
        len(search - combined),
        len(desired - combined),
        len(combined - desired),
    ]
    if teacher is None:
        return [*items, *(["–"] * 4)]
    return [
        *items,
        len(teacher),
        len(teacher & combined),
        len(teacher - combined),
        len((teacher & desired) - combined),
    ]


def decomposition(teacher, files):
    search, removed, repacked, active = files
    missing = search - active
    steps = []
    for prev, now in zip(
        (search, removed, repacked), (removed, repacked, active), strict=True
    ):
        steps.append(
            [
                len(now),
                len(now - prev),
                len(prev - now),
                len(teacher & now),
                len(teacher - now),
                len(missing),
                len(missing & now),
                len(missing & now & teacher),
            ]
        )
    return steps


def metrics():
    results = []
    costs = []
    effects = []
    if trial.marker(mix.BOTH, "tools").exists():
        target = g.categories("direct", g.teacher("direct"))
        docs = [
            g.c.checked(g.RAW, "direct"),
            g.checked("matched", "direct"),
            g.c.checked(mix.e.COMMON, "direct"),
            trial.checked(mix.BOTH, "tools"),
        ]
        evidence = {
            k: g.categories("direct", values)
            for k, (values, _) in zip(PARENTS, docs, strict=True)
        }
        for key, (n, goal) in target.items():
            scores = {k: v[key][1] for k, v in evidence.items()}
            if len(set.union(goal, *scores.values())) > n:
                raise ValueError("Inconsistent catalog")
            results.append(row("Catalog", key, n, *union_scores(scores, goal)))
        for k, (_, doc) in zip(PARENTS, docs, strict=True):
            elapsed = sum(doc[x]["seconds"] for x in ("first", "second"))
            costs.append(
                row(
                    "Catalog",
                    k,
                    f"{elapsed:.2f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
        if all(trial.marker(k, "tools").exists() for k in trial.mute.FIELDS):
            for k in trial.mute.FIELDS:
                values, doc = trial.checked(k, "tools")
                evidence[k] = g.categories("direct", values)
                elapsed = sum(doc[key]["seconds"] for key in ("first", "second"))
                costs.append(
                    row(
                        "Catalog",
                        k,
                        f"{elapsed:.2f}",
                        f"{sum(doc['buffers'].values()):,.2f}",
                    )
                )
            order = (mix.TOOL, *trial.mute.FIELDS, mix.BOTH)
            for key, (_, goal) in target.items():
                steps = decomposition(goal, [evidence[k][key][1] for k in order])
                effects.extend(
                    row(key, stage, *v)
                    for stage, v in zip(order[1:], steps, strict=True)
                )
    if all(trial.marker(k, "logic").exists() for k in (mix.TOOL, mix.BOTH)):
        scores = {}
        for k in PARENTS:
            doc = (
                trial.checked(k, "logic")
                if k in (mix.TOOL, mix.BOTH)
                else test.checked(k)
            )
            arm = doc["modes"]["00"]
            scores[k] = arm["scores"]
            costs.append(
                row(
                    "Short replies",
                    k,
                    f"{arm['seconds']:.2f}",
                    f"{sum(doc['buffers'].values()):,.2f}",
                )
            )
        for panel, bench in g.b.TEST.items():
            goal = transfer.reference(panel, bench, 24)
            for name, suffix in (("Brief", ""), ("Extended", " extended")):
                sets = {k: test.t.e.pairs(v[panel + suffix]) for k, v in scores.items()}
                results.append(row(panel, name, 72, *union_scores(sets, goal)))
        for key in test.trial.GUARDS:
            sets = {
                k: {i for i, v in enumerate(s[key]) if v == "correct"}
                for k, s in scores.items()
            }
            results.append(
                row("Guard", key, len(scores["raw"][key]), *union_scores(sets, None))
            )
    return results, costs, effects


@mix.source_snapshot()
def report():
    if not mix.DONE.exists():
        return []
    mix.checked()
    rows, usage, effects = metrics()
    cfg = mix.read(mix.DONE)["config"]
    lines = [
        "### Can the same small file retain both edits?",
        "",
        f"The [composition test](ACTIVATIONS.md#can-one-physical-file-retain-two-independently-edited-skills) copies three logic tensors into the file with eight search tensors. A byte comparison verified each changed tensor against its source and every unchanged region against the common parent. Each file has {cfg['parameters']:,} parameters and occupies {cfg['bytes']:,} bytes. No activation switching or extra inference weights are required.",
        "",
    ]
    if not rows:
        return lines
    intervention = []
    if effects:
        intervention = [
            "### Does the damage come from removing or activating the rows?",
            "",
            "The [ordered ablation](ACTIVATIONS.md#which-part-of-the-transfer-cost-successful-searches) begins with Search. Removed silences its original 24 up rows. Repacked keeps them silent and installs the new gate and output group. Combined reactivates the fitted rows. Gains and losses compare adjacent steps. Original losses are cases solved by Search that Combined misses. Recovered counts how many of those same cases the current step solves. The last column restricts recoveries to teacher successes.",
            "",
            "| Task | Step | Correct | Gained | Lost | Teacher kept | Teacher missed | Original losses | Recovered | Teacher recoveries |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *effects,
            "",
        ]
    return [
        *lines,
        "All scores use 24 tokens per reply. Raw is the unmodified cut, Logic is the matched transfer, and Search is the earlier evidence edit. Either counts distinct successes of those two edits. Losses count the successes absent from the combined model. New counts combined successes absent from both edits. The last column counts teacher successes solved by at least one edit and lost when combined. Dashes indicate an unavailable teacher comparison.",
        "",
        "Catalog rows count complete minimal searches or reading controls. Brief and Extended count paired logic answers. The teacher uses its normal brief instruction for both. Guard rows count individual answers. All results are static deployments.",
        "",
        "| Panel | Task | Cases | Raw | Logic | Search | Either | Combined | Logic losses | Search losses | Either lost | New | Teacher | Kept | Missed | Shared losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Inference times exclude loading. Catalog totals cover both catalogs. Short replies include all presentations and guard prompts. File labels follow the same order as above, with matched denoting the logic edit.",
        "",
        "| Test | File | Seconds | Device buffers MiB |",
        "|---|---|---:|---:|",
        *usage,
        "",
        *intervention,
    ]
