"""Aggregate matched contexts, projected interventions and deployed outcomes."""

from random import Random
from statistics import fmean
from types import SimpleNamespace

import dense_action_report as actions
import dense_clutter_check as check
import dense_clutter_control as controls
import dense_rebalance_margin as margin
import dense_request_report as decisions
import evidence_choice as evidence
from followups import row
from width_study import read

fit, t = check.fit, check.t
cap = fit.cap
START = "**How much do the words on unrelated records matter?**"


def interval(old, after, n):
    delta = [0] * n
    for key in after - old:
        delta[key[0]] += 1
    for key in old - after:
        delta[key[0]] -= 1
    rng = Random(83725)
    vals = sorted(sum(rng.choices(delta, k=n)) for _ in range(1000))
    return f"{vals[24]} to {vals[974]}"


def observations(k, data, truth):
    rows = []
    sets = []
    for j, name in enumerate(cap.cases.FORMS):
        part = data["records"][j * cap.TRAIN : (j + 1) * cap.TRAIN]
        margins = fit.margins(part)
        hit = {
            (i // 20, i)
            for i, (v, y) in enumerate(zip(margins, truth, strict=True))
            if v * y > 0
        }
        sets.append(hit)
        if not j:
            original = margins
        rows.append(
            row(
                k,
                name,
                len(hit),
                len(hit - sets[0]),
                len(sets[0] - hit),
                sum(v > 0 for v in margins),
                f"{fmean(a - b for a, b in zip(margins, original, strict=True)):.3f}",
                sum(
                    r[4] == data["tokens"][int(y < 0)]
                    for r, y in zip(part, truth, strict=True)
                ),
            )
        )
    _, cards, other = sets
    return rows, row(
        k, len(cards - other), len(other - cards), interval(other, cards, 8)
    )


def summaries():
    obs, control, estimates = [], [], []
    for k in cap.FILES:
        if not cap.stage(k).marker(k).exists():
            continue
        rows, comparison = observations(k, cap.check(k), fit.labels())
        obs.extend(rows)
        control.append(comparison)
        if k not in fit.FILES or not fit.marker(k).is_file():
            continue
        doc = fit.checked(k)
        for arm, edit in doc["edits"].items():
            estimates.append(
                row(
                    k,
                    arm,
                    edit["right"],
                    *(f"{edit[v]:.6f}" for v in ("rmse", "guard", "rounding", "drift")),
                )
            )
    if not obs:
        return []
    lines = [
        START
        + " [Vary the labels on two records](ACTIVATIONS.md#can-the-student-learn-to-discount-extra-records-from-its-own-activations) on 160 training questions. Cards and Shipping differ by exactly eight tokens. Correct counts a strictly higher score for the teacher's verdict than the opposite one. Gained and Lost compare with Original. Shift measures the mean change in YES minus NO score. Top requires the correct first word across the full vocabulary.",
        "",
        "| File | Records | Correct | Gained | Lost | Prefer YES | Shift | Top |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *obs,
        "",
        "Paired changes from Shipping to Cards. The approximate 95% intervals for net change resample the eight exhibits 1,000 times. These are reused training exhibits.",
        "",
        "| File | Gained | Lost | Net interval |",
        "|---|---:|---:|---:|",
        *control,
        "",
    ]
    if estimates:
        lines.extend(
            [
                "**How much can two spare slots change?** Match transfers the student's clean margin to the extra-card prompt. Mean teaches the average shift, Rotate assigns the opposite question's margin and Teacher targets the 120B verdict. These counts estimate correct training margins at the original normalization scale. RMSE measures the fit of the rounded corrections. Guard, Rounding and Drift are maximum absolute changes at protected positions, from rounding and at the other fifteen readouts.",
                "",
                "| File | Rule | Estimate /160 | RMSE | Guard | Rounding | Drift |",
                "|---|---|---:|---:|---:|---:|---:|",
                *estimates,
                "",
            ]
        )
    return lines


def differences(record):
    """Score one-axis interventions within a fixed question and exhibit."""
    from itertools import product

    universe = set(product(range(12), (-1, 1), (-2, 2), (True, False)))
    valid, yes, solved = (record[k] for k in ("answered", "yes", "solved"))
    if not (yes <= valid <= universe and solved <= valid):
        raise ValueError("Inconsistent answer sets")
    result = []
    for axis in (1, 2, 3):
        pairs = []
        for item in valid:
            other = list(item)
            other[axis] = -item[axis] if axis != 3 else not item[axis]
            mate = tuple(other)
            if item < mate and mate in valid:
                pairs.append((item, mate))
        result.extend(
            (
                len(pairs),
                sum((a in yes) != (b in yes) for a, b in pairs),
                sum(a in solved and b in solved for a, b in pairs),
            )
        )
    return result


def fresh(stage=None):
    changes = []
    stage = check.stage() if stage is None else stage
    rows, cost, results, miss = [], [], [], []
    old, teachers = {}, {}
    for name in (check.TEACHER, *stage.ARMS):
        if not stage.marker(name).is_file():
            continue
        cfg, data, hit = stage.experiment().checked(name)
        if name == check.TEACHER:
            teachers = hit
            for limit, entry in hit.items():
                for form in cap.cases.FORMS:
                    ref = entry[form]
                    rows.append(summary(f"120B {limit}", form, ref))
                    changes.append(row(f"120B {limit}", form, *differences(ref)))
            continue
        k, rule = stage.ARMS[name]
        cur = hit[t.FIRST]
        if rule == check.JOINT:
            old[k] = cur
        for form in cap.cases.FORMS:
            ref = cur[form]
            rows.append(summary(name, form, ref))
            changes.append(row(name, form, *differences(ref)))
            baseline = old[k][form]
            a, b = baseline["solved"], ref["solved"]
            s, u = baseline["groups"], ref["groups"]
            results.append(
                row(
                    name,
                    form,
                    len(b - a),
                    len(a - b),
                    interval(a, b, 12),
                    len(u - s),
                    len(s - u),
                )
            )
            for limit, entry in teachers.items():
                gold = entry[form]
                miss.append(
                    row(
                        name,
                        form,
                        limit,
                        len(gold["solved"]),
                        len(gold["solved"] - b),
                        len(gold["groups"]),
                        len(gold["groups"] - u),
                    )
                )
        for order, d in data["trials"].items():
            cost.append(
                row(
                    name,
                    order,
                    cfg["parameters"],
                    cfg["bytes"],
                    f"{sum(data['buffers'].values()):.2f}",
                    d["tokens"],
                    f"{d['seconds']:.2f}",
                )
            )
    if not rows:
        return []
    lines = [
        "**Can the weight change handle new exhibits?** [Compare three contexts](ACTIVATIONS.md#does-the-response-repair-survive-new-exhibits) with 96 held-out questions each. A correct reply requires both the right verdict and the two citations. Each group requires all eight answers on one exhibit, varying the relevant value, irrelevant value and wording. The model receives both results.",
        "",
        "| Deployment | Records | Answered | YES | Right verdict | Cited | Correct | Groups /12 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "**What changes the decision?** Each axis has 48 pairs of prompts. Compare two relevant measurements, two unrelated measurements or two opposite questions, changing only one at a time. Count pairs with two valid replies, pairs where the verdict changed and pairs with two fully correct answers. The verdict should change for the relevant measurement and opposite question, and stay fixed for the unrelated measurement.",
        "",
        "| Deployment | Records | Relevant valid | Changed | Correct | Unrelated valid | Changed | Correct | Opposite valid | Changed | Correct |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]
    if results:
        lines.extend(
            [
                "Changes compare against Joint at the same width and in the same context. The approximate 95% interval for net answers resamples the twelve exhibits together with all their variants 1,000 times.",
                "",
                "| Deployment | Records | Gained | Lost | Net interval | Groups gained | Groups lost |",
                "|---|---|---:|---:|---:|---:|---:|",
                *results,
                "",
                "| Deployment | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
                "|---|---|---:|---:|---:|---:|---:|",
                *cost,
                "",
            ]
        )
    if miss:
        lines.extend(
            [
                "| Deployment | Records | Budget | Teacher | Missed | Teacher groups | Missed groups |",
                "|---|---|---:|---:|---:|---:|---:|",
                *miss,
                "",
            ]
        )
    return lines


def summary(name, form, v):
    return row(
        name,
        form,
        *(
            len(v[key])
            for key in ("answered", "yes", "right", "cited", "solved", "groups")
        ),
    )


def ends(catalog):
    source = read(t.e.g.h.x.h.SNAPSHOT)
    data = catalog["runs"][t.e.STATIC][t.FIRST]["data"]
    reached, solved = set(), set()
    early = 0
    for name, module in (("first", t.e.g.t.task), ("second", t.e.g)):
        for q, record in zip(module.panel(), data[name]["rows"], strict=True):
            if record["uid"] != q["uid"]:
                raise ValueError("Unmatched endpoint")
            calls = record["actions"]
            if q["need"] != "both" or tuple(calls[0][:2]) != ("facts", q["name"]):
                continue
            early += calls[1][0] == "answer"
            if tuple(calls[1][:2]) != ("web", q["month"]):
                continue
            key = (name, q["uid"])
            reached.add(key)
            if evidence.score(q, calls, source, 24, module.book)["correct"]:
                solved.add(key)
    return reached, solved, early


def report():
    lines = summaries()
    links, shared = [], []
    for k in fit.FILES:
        stage = controls.stage(k)
        for panel in t.PANELS:
            lines.extend(
                v.replace(
                    "after the tool correction", "after the paired context correction"
                )
                for v in decisions.runs(panel, stage)
            )
        for arm in (stage.joint, *fit.ARMS):
            if arm != stage.joint and not stage.marker(k, arm, t.TRANSFER).exists():
                continue
            if arm == stage.joint and not any(
                stage.marker(k, a, t.TRANSFER).exists() for a in fit.ARMS
            ):
                continue
            trial = stage.action if arm == stage.joint else stage
            data = trial.checked(k, arm, t.TRANSFER)[1]
            metrics = margin.chain(data["catalog"])
            links.append(row(k, arm, *metrics))
            reached, solved, early = ends(data["catalog"])
            if len(reached) != metrics[1] or len(solved) != metrics[-1]:
                raise ValueError("Inconsistent matched search counts")
            if arm == stage.joint:
                prior, successes = reached, solved
            common = prior & reached
            old, new = successes & common, solved & common
            shared.append(
                row(
                    k,
                    arm,
                    early,
                    len(common),
                    len(old),
                    len(new),
                    len(new - old),
                    len(old - new),
                    len(reached - prior),
                    len(prior - reached),
                )
            )
        reporting = cap.parent.isolated(actions)
        reporting.request = SimpleNamespace(f=stage.f, trial=stage)
        lines.extend(reporting.unrelated(stage.stages()[1], True))
    if links:
        lines.extend(
            [
                "**What followed two correct requests?** Count starts and second actions on 96 two-call searches. The final four columns cover searches with both calls correct.",
                "",
                "| File | Rule | First | Both | Repeat | Wrong month | Other | Answer | YES | Cited | Correct |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *links,
                "",
                "Early counts answers after only the first correct call. Compare decisions on histories both files actually reached. The last two columns count changes in which histories were reached. Each comparison uses Joint as the reference.",
                "",
                "| File | Rule | Early | Shared | Joint right | Now right | Gained | Lost | New histories | Lost histories |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *shared,
                "",
            ]
        )
    return [*lines, *fresh()]
