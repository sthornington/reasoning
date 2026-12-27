"""Aggregate internal measurements and independent skill overlap after distillation."""

from math import sqrt
from statistics import mean

import contrast_report as retention
import live_reserve as live
import long_routes as routes
import selective_deploy as d
import selective_edit as e
from bit_cpu_report import joint_grid
from followups import row
from logic_report import compare_retention, live_scores
from prefix_report import direct
from reasoning_guard_report import TITLES

SIZES = {"narrow": "2.45B", "core": "3.22B"}


def local_metrics(results, arm):
    base = results["full"]["energy"]
    record = results[arm]
    ratios = [
        sqrt(record["energy"][k] / base["routes" if k == "residual" else k])
        for k in ("norm", "routes", "residual", "evidence", "work")
    ]
    return [
        *(f"{x:.2%}" for x in ratios),
        *(f"{mean(record['distance'][k]):.5f}" for k in e.CONTEXTS),
    ]


def activation():
    rows = []
    for role, size in SIZES.items():
        if not e.marker(role).is_file():
            continue
        data = e.verified(role)
        for arm, name in e.ARMS.items():
            rows.append(row(size, name, *local_metrics(data["results"], arm)))
    if not rows:
        return []
    return [
        "## Can the same edit teach a rule and spare other decisions?",
        "",
        "Train on 288 answers from the deliberating 120B teacher. The labels agree with the answer key throughout. Use the original 3.22B source and the 2.45B file from the unrelated-change calibration. [Fit the change to the activations](ACTIVATIONS.md#can-an-edit-follow-the-activations-of-one-skill) of route questions while reducing its effect on evidence and generated work. Compare with the full edit and a control that rescales each original update to the fitted norm before rounding.",
        "",
        "Percentages measure the size of each change relative to the full update after rounding. Routes, Evidence and Work use the original activations at twelve projections on separate examples. Route error measures the difference from the full update’s response on routes. A large response alone need not preserve its direction.",
        "",
        "The last three columns measure total variation of the actual next-token distribution from the unedited model with all changes in place. We observe 72 routes, 64 evidence requests and 16 prefixes of work. A lower number on unrelated inputs is desirable. This probe supplies the work and tests no final answers. Each edit must reproduce the activation intervention, source rollback and independent reload.",
        "",
        "| Size | Edit | Norm | Routes | Route error | Evidence | Work | Route TV | Evidence TV | Work TV |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def short():
    t = d.trace
    qs = routes.panel(routes.FINAL)
    teacher = routes.attempts("teacher", routes.path_for("teacher").name, "direct")[0]
    long_teacher = routes.attempts(
        "teacher", routes.path_for("teacher").name, routes.MODE
    )[0]
    conditions, decisions, shifts = [], [], []
    for source, size in SIZES.items():
        base = d.REFERENCES[source]
        prior = direct(t.config(base), t.tag(base), t.MODELS[base])
        data = {"source": prior}
        for arm in e.ARMS:
            key = f"selective-{source}-{arm}"
            if not t.tool.done(key).is_file():
                continue
            data[arm] = direct(d.config(source, arm), key, e.name(source, arm))
        if len(data) < 2:
            continue
        labs = {"source": "Unchanged", **e.ARMS}
        groups = {}
        for arm, scores in data.items():
            hits = [q.uid in scores["Routes"] for q in qs]
            triples, squares = joint_grid(hits, qs, (2, 4, 5, 6))
            groups[arm] = triples
            stops = sum(
                all(hits[i + j] for j in (0, 3, 6, 9)) for i in range(288) if i % 12 < 3
            )
            starts = sum(all(hits[i : i + 3]) for i in range(0, 288, 3))
            conditions.append(
                row(
                    size,
                    labs[arm],
                    sum(hits),
                    starts,
                    stops,
                    len(triples),
                    len(groups["source"] - triples),
                    len(squares),
                    len(teacher - scores["Routes"]),
                    len(long_teacher - scores["Routes"]),
                )
            )
            if arm == "source":
                continue
            for k, before in prior.items():
                if k == "Routes":
                    continue
                after = scores[k]
                decisions.append(
                    row(
                        size,
                        labs[arm],
                        k,
                        len(before),
                        len(after),
                        len(before & after),
                        len(before - after),
                        len(after - before),
                    )
                )
            for initial in ("source", "full", "scale"):
                if initial not in data or (arm != "selective" and initial != "source"):
                    continue
                shifts.append(
                    row(
                        size,
                        labs[initial],
                        labs[arm],
                        *retention.route_change(
                            qs, data[initial]["Routes"], scores["Routes"]
                        ),
                    )
                )
    if not conditions:
        return []
    return [
        "### Does route distillation survive Q4 export?",
        "",
        f"Each standalone student has 24 tokens. Each 2.45B file occupies 1,552,260,000 bytes. Each 3.22B file occupies 2,143,632,288 bytes. The teacher solved {len(teacher)} of 288 at 24 tokens and {len(long_teacher)} at 768. The last two columns count the teacher successes missed at those limits. Only the first comparison matches budgets.",
        "",
        "Starts requires every start at one depth. Stops requires every depth for one start. The [overlapping trios and sets of four](#do-the-smaller-files-preserve-both-parts-of-a-route-instruction) vary both instructions. Lost counts trios the source solved that the edit missed.",
        "",
        "| Size | Edit | Exact /288 | Starts /96 | Stops /72 | Trios /1,728 | Lost | Four /432 | Missed 24 | Missed 768 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *conditions,
        "",
        "Changes in exact answers resample 24 families for the exploratory intervals. The same development families have informed earlier experiments.",
        "",
        "| Size | From | To | Kept | Lost | New | Improved /24 | Net pp | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *shifts,
        "",
        "Each guard uses the same 24-token limit before and after the edit. Read supplies evidence while Search requires independent tool calls on the frozen sources.",
        "",
        "| Size | Edit | Guard | Before | Edited | Kept | Lost | New |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *decisions,
        "",
    ]


def deadline():
    summary, detail = [], []
    for key, (role, arm) in d.ROLES.items():
        if not live.path(key, "reserve").is_file():
            continue
        before, _ = live_scores(d.BASELINES[role], "reserve")
        teacher, _ = live_scores("teacher", "ordinary")
        actual, data = live_scores(key, "reserve")
        counts = compare_retention(before, actual, teacher)
        for skill, results in counts.items():
            detail.append(
                row(
                    SIZES[role],
                    e.ARMS[arm],
                    TITLES[skill],
                    len(before[skill]),
                    len(actual[skill]),
                    *results,
                )
            )
        summary.append(
            row(
                SIZES[role],
                e.ARMS[arm],
                sum(len(y) for k, y in actual.items() if k != "game"),
                len(actual["game"]),
                f"{sum(data['buffers'].values()):,.0f}",
                f"{sum(elapsed for elapsed, _ in data['calls']):.1f}",
            )
        )
    if not summary:
        return []
    return [
        "### Did training preserve independent reasoning and interactive play?",
        "",
        "The live deadline allows 768 tokens per reply, with space reserved for the answer. GPU MiB totals reported buffers. Seconds sum generation calls.",
        "",
        "| Size | Edit | Pairs /112 | Wins /24 | MiB | Seconds |",
        "|---|---|---:|---:|---:|---:|",
        *summary,
        "",
        "Kept, Lost and New follow exact source successes at the same width. Missed counts 120B teacher successes absent from the edited model. The last two columns restrict losses and gains to teacher successes.",
        "",
        "| Size | Edit | Skill | Before | After | Kept | Lost | New | Missed | Teacher lost | Teacher gained |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *detail,
        "",
    ]


def report():
    result = activation()
    if result:
        result.extend(short())
        result.extend(revision_results())
        result.extend(deadline())
    return result


def revision_scores(rows, questions=None):
    import route_revision as revision

    hits = [
        r["done"] and r["answer"] == q.gold
        for q, r in zip(
            revision.fresh() if questions is None else questions, rows, strict=True
        )
    ]
    stay = {i // 4 for i in range(0, len(hits), 4) if all(hits[i : i + 2])}
    change = {i // 4 for i in range(0, len(hits), 4) if all(hits[i + 2 : i + 4])}
    both = stay & change
    complete = {i // 12 for i in range(0, len(hits), 12) if all(hits[i : i + 12])}
    return [
        sum(hits),
        sum(not r["done"] for r in rows),
        len(stay),
        len(change),
        len(both),
        len(complete),
    ], both


def revision_results():
    import route_revision as v

    main, retained = [], []
    for mode, budget in v.r.MODES.items():
        groups = {}
        for k in ("teacher", *v.STUDENTS):
            if not v.marker(k, mode).is_file():
                continue
            result, current = revision_scores(v.checked(k, mode))
            groups[k] = current
            if k == "teacher":
                size, label = "120B", "Teacher"
            elif k in v.PARENTS:
                size, label = SIZES[v.PARENTS[k]], "Unchanged"
            else:
                role, arm = d.ROLES[k]
                size, label = SIZES[role], e.ARMS[arm]
                before = groups.get("parent-" + role)
                if before is not None:
                    retained.append(
                        row(
                            budget,
                            size,
                            label,
                            len(before & current),
                            len(before - current),
                            len(current - before),
                        )
                    )
            teacher = groups.get("teacher")
            missed = (
                "–" if teacher is None or k == "teacher" else len(teacher - current)
            )
            main.append(row(budget, size, label, *result, missed))
    if not main:
        return []
    out = [
        "### Does the student react only to relevant changes?",
        "",
        "Each of 16 new maps contains seven tables. Change the fourth table. A question about the third step must keep its answer. A question about the sixth must change it. The last table is always irrelevant. All questions are asked independently with no supplied work. [Protocol](ACTIVATIONS.md#when-should-a-revised-instruction-change-the-answer)",
        "",
        "Stable and Changed each require two exact answers. Both requires all four for one start. Maps requires all twelve for all three starts. Missed counts the teacher’s complete sets of four that a file lost at the same budget. A dash means the comparison is unavailable. Cut counts unfinished replies.",
        "",
        "| Tokens | Size | Edit | Right /192 | Cut | Stable /48 | Changed /48 | Both /48 | Maps /16 | Missed |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *main,
        "",
    ]
    if retained:
        out.extend(
            [
                "These changes count complete sets of four against the unchanged file of the same size.",
                "",
                "| Tokens | Size | Edit | Kept | Lost | New |",
                "|---:|---|---|---:|---:|---:|",
                *retained,
                "",
            ]
        )
    return out
