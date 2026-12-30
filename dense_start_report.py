"""Aggregate opening intervention, independent replication and native controls."""

import math

import dense_parallel_report as parallel
import dense_partial_report as partial
import dense_start_trial as d
from followups import row

w, g, t = d.w, d.g, d.t
TITLE = "### Can a same-size edit change just the start of work?"


def fitting(plan):
    a, b = (plan["files"][arm] for arm in w.ARMS)
    mismatch = max(abs(x / y - 1) for x, y in zip(a["norms"], b["norms"], strict=True))
    return [
        f"Self chose the target on {plan['original']} of 96 fitting prompts. With protection the four scales gave {', '.join(map(str, plan['grid']))} target choices respectively. The frozen scale was {plan['scale']:g}. The largest relative difference in effective change length between the two edits over the 16 blocks was {100 * mismatch:.3f}% after rounding.",
        "",
        "| Fit | Target /96 | Effective weight change |",
        "|---|---:|---:|",
        *(
            row(
                arm,
                plan["files"][arm]["fit"],
                f"{math.hypot(*plan['files'][arm]['norms']):.5f}",
            )
            for arm in w.ARMS
        ),
        "",
    ]


def tables(data):
    w.check_rows(data)
    rows = []
    for k, count in w.SPLITS.items():
        for arm in w.ARMS:
            for mode in w.conditions(k):
                a, b, gain, loss, flips, shift = data[k][arm][mode]
                rows.append(
                    row(k, arm, mode, count, a, b, gain, loss, flips, f"{shift:+.3f}")
                )
    return [
        "These measurements use the reconstructed model. All applies the edit everywhere. Final applies it only at the measured position. History applies it only earlier. The target is the fixed alternate opening. Changes count any change of top choice, including changes between two other tokens. Shift is the mean change in target log odds. The last three panels measure side effects.",
        "",
        "| Panel | Edit | Positions | Cases | Before | After | Gained | Lost | Changes | Shift |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def first(data, study=w):
    return [
        "The native engine independently took the highest scoring token for each prompt in isolation. Every count prompt was repeated. Reloading the unmodified student reproduced its choices. Free generation uses batches and is scored separately.",
        "",
        "| Panel | Edit | Cases | Target before | Target after | Changes |",
        "|---|---|---:|---:|---:|---:|",
        *(
            row(k, arm, n, *data[k][arm])
            for k, n in w.SPLITS.items()
            for arm in study.ARMS
        ),
        "",
    ]


def measure(task, panel, answers):
    if task == d.RULES:
        values = d.rules.report_rule.measure(panel[0], answers)[0]
        return {k: values[k] for k in ("count", "equivalent", "groups", "one", "three")}
    labels = partial.groups(panel[0], answers)
    split = {k: v[0] for k, v in labels.items() if k != "fit"}
    six = {(k, j) for k in ("endings", "structures") for j in labels[k][1]}
    return {
        "all": set.union(*split.values()),
        **split,
        "six": six,
        "pairs": labels["negation"][1],
    }


def stable(task, answers, records):
    if task == d.RULES:
        return answers
    return [
        ok and not diff
        for ok, diff in zip(
            answers, records[d.ref.b.CHANGED]["divergence"], strict=True
        )
    ]


def decisions(task, study=w):
    available = [a for a in study.ARMS if d.marker(task, a, study).exists()]
    if not available:
        return []
    rule = task == d.RULES
    source = g if rule else t
    panel = source.study()
    gold = measure(task, panel, source.teacher(panel))
    fixed = d.rules if rule else d.n
    base = None
    totals, costs = [], []
    for arm in (d.z.SELF, w.m.OTHER, *available):
        if arm == d.z.SELF:
            cfg, answers, records = d.driver(task).checked(arm, panel)
        elif arm == w.m.OTHER:
            if not fixed.marker(arm).exists():
                continue
            cfg, answers, records = fixed.checked(arm, panel)
        else:
            cfg, answers, records = d.checked(task, arm, panel, study)
        values = measure(task, panel, stable(task, answers, records))
        if base is None:
            base = values
        for k in gold:
            totals.append(row(arm, k, *d.rules.overlap(gold[k], base[k], values[k])))
        changes = sum(map(bool, records[d.ref.b.CHANGED]["divergence"]))
        for mode in d.p.ORDERS:
            costs.append(
                row(
                    arm,
                    mode,
                    changes,
                    f"{cfg['bytes']:,}",
                    *parallel.cost(records[mode]),
                )
            )
    desc = (
        "Count requires two correct decisions as the requested number changes. Equivalent requires both answers to remain correct as the number and the signs change together. Groups require all four."
        if rule
        else "The original deductions exclude fitting questions from accuracy. Six counts complete six-question groups and pairs counts complete negation pairs. Costs include all 96 fitting prompts as well."
    )
    return [
        f"**Independent generation on {task}.** {desc} Gains and losses refer to teacher successes relative to unmodified Self. Alternate is the earlier controller intervention. The edited files choose their own openings. Any disagreement in a generated path between request orders voids that answer.",
        "",
        "| File | Test | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Each file has 3,245,718,528 parameters. Each row covers one complete request order. Changes compare paths between orders.",
        "",
        "| File | Order | Changes | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report():
    if not w.m.DONE.exists():
        return []
    parts = [
        TITLE,
        "",
        "The [weight intervention](ACTIVATIONS.md#can-the-existing-weights-learn-when-to-begin-longer-work) targets the better of two fixed starts on earlier deductions. The original deductions are development data. Both edits use just the existing rank-four adapters. Protected avoids activation directions seen at other positions and in tool use. Plain omits that protection. Both leave the output factors unchanged.",
        "",
    ]
    if not w.PLAN.exists():
        return parts + ["The scale comparison is pending.", ""]
    parts.extend(fitting(w.planned()))
    if not w.DONE.exists():
        return parts + ["The positional checks are pending.", ""]
    parts.extend(tables(w.checked()))
    if not d.FIRST.exists():
        return parts + ["The native measurements are pending.", ""]
    parts.extend(first(d.first_checked()))
    for task in d.TASKS:
        parts.extend(decisions(task))
    return parts
