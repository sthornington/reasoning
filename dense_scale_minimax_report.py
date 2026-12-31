"""Distinguish lower local activation error from retained teacher decisions."""

from statistics import mean

import dense_scale_exchange_report as old
import dense_scale_minimax_pairs as pairs
import dense_scale_minimax_trial as trial
from dense_channel_report import table
from followups import row

d, c, t = trial.d, trial.c, trial.t
s, entry = d.study, old.entry
START = "**Does protecting the most disturbed layer conserve the decisions?**"
TASKS = "questions", "question change", "evidence", "evidence change"


def options(n):
    return tuple(method + str(n) for method in ("residual", "joint", "sum", "rotate"))


def comparisons():
    for n in s.CUTS:
        ref, joint, simple, rotated = options(n)
        yield "padded", joint
        yield ref, joint
        yield ref, simple
        yield ref, rotated
        yield simple, joint
        yield rotated, joint


def local():
    fit, held = s.checked(), s.tested()
    plan = fit["plan"]
    refs = d.previous.checked()["refs"] | d.checked(verify=True)["refs"]
    sizes, losses, details = [], [], []
    for n in s.CUTS:
        for m in options(n):
            drop = plan.get(m, [n] * len(s.f.LAYERS))
            train = [
                rec["joint"][k - 1] for rec, k in zip(fit["rows"], drop, strict=True)
            ]
            test = [rec["loss"][m] for rec in held]
            item = refs[m]
            sizes.append(
                row(
                    m,
                    item["parameters"],
                    item["bytes"],
                    min(drop),
                    max(drop),
                    sum(abs(v - n) for v in drop) // 2,
                )
            )
            for name, values in (("fit", train), ("held", test)):
                peak, i, j = max(
                    (v, i, j)
                    for i, loss in enumerate(values)
                    for j, v in enumerate(loss)
                )
                losses.append(
                    row(
                        m,
                        name,
                        TASKS[j],
                        i,
                        f"{peak:.6f}",
                        f"{mean(map(mean, values)):.6f}",
                        *(f"{mean(group):.6f}" for group in zip(*values, strict=True)),
                    )
                )
            for k, values in enumerate(test):
                details.append(row(m, k, drop[k], *(f"{x:.6f}" for x in values)))
    err = max(r["restore"] for r in fit["rows"] + held)
    return [
        START
        + " [Protocol](ACTIVATIONS.md#can-we-protect-the-most-disturbed-layer-at-the-same-physical-size). Residual uses the same cut count at every layer. Joint chooses counts to reduce the worst measured error from removing groups together. Sum estimates that error by adding individual effects. Rotate moves the Joint widths halfway around each layer class. All use the same group ordering. Moved counts groups transferred between layers.",
        "",
        *table("File/Parameters/Bytes/Min removed/Max removed/Moved", sizes, 1),
        f"Relative squared movement of the next attention input on unmodified upstream states. Q and E measure the individual outputs for questions and evidence. Change measures matched differences. Peak is the maximum over all layers and four views. Reversing deletions recovered the normalized input with maximum relative discrepancy {err:.3g}.",
        "",
        *table("File/Panel/Peak view/Layer/Peak/Mean/Q/Q change/E/E change", losses, 3),
        "Held measurements and number of removed groups per layer.",
        "",
        *table("File/Layer/Removed/Q/Q change/E/E change", details, 1),
    ]


def decisions(name):
    model = trial.stage(name)
    prev = trial.prior.original(name)
    if not model.marker(c.RESET).is_file():
        return [], None
    for z in (model, prev):
        z.checked(c.RESET)
    qs, teacher, docs = old.references(name)
    docs.update({m: prev.checked(m) for m in s.REFS})
    docs.update({m: model.checked(m) for m in d.ARMS})
    return scores(name, qs, teacher, docs)


def scores(name, qs, teacher, docs):
    if len({v["tokens"] for v in docs.values()}) != 1:
        raise ValueError("Unmatched token histories")
    kinds = sorted({q.kind for q in qs})
    target = entry.r.score(qs, teacher, kinds)
    groups = [sorted({q.group for q in qs if q.kind == k}) for k in kinds]
    rec = {m: entry.r.score(qs, doc["rows"], kinds) for m, doc in docs.items()}
    kept = {
        m: tuple(len(sets[u] & target[1][u]) for u in old.UNITS)
        for m, (_, sets) in rec.items()
    }
    stats, moves, bands, costs, by_kind = [], [], [], [], []
    for m, doc in docs.items():
        stats.append(row(m, *rec[m][0], *kept[m]))
        costs.append(
            row(
                m,
                sum(x[2] for x in doc["rows"]),
                sum(not x[3] for x in doc["rows"]),
                f"{sum(doc['buffers'].values()):.2f}",
                f"{doc['seconds']:.2f}",
            )
        )
    for a, b in comparisons():
        for unit, counts in entry.r.movements(rec, a, b, target):
            if unit not in old.UNITS:
                continue
            moves.append(row(a, b, unit, *counts))
            if name in trial.PRIMARY:
                changes = entry.groups.change(
                    groups, rec[a][1][unit], rec[b][1][unit], target[1][unit]
                )
                bands.append(row(a, b, unit, *entry.groups.describe(changes)))
    if name in trial.PRIMARY:
        for k in kinds:
            goal = entry.r.score(qs, teacher, [k])
            for m, doc in docs.items():
                result = entry.r.score(qs, doc["rows"], [k])
                by_kind.append(
                    row(
                        k,
                        m,
                        *(
                            n
                            for u in old.UNITS
                            for n in (len(goal[1][u]), len(goal[1][u] & result[1][u]))
                        ),
                    )
                )
    lines = [
        f"**{name.title()} answers after reloading.** Direct allows 24 tokens. Right and Wrong count pairs with both choices right or both wrong. Both requires both instructions and Complete all twelve replies. Kept and Pairs count the teacher’s successes retained.",
        "",
        *table(
            "File/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs", stats, 1
        ),
        "Changes on the same teacher successes.",
        "",
        *table(
            "From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
    ]
    if by_kind:
        lines.extend(pairs.report(qs,teacher,docs,rec,target,comparisons()))
        lines += [
            "Teacher successes by task.",
            "",
            *table("Task/File/Answers/Kept/Reversals/Kept", by_kind, 2),
            "Central 95% ranges for the net change by resampling whole problem groups within each task.",
            "",
            *table("From/To/Unit/Groups/Up/Tie/Down/Net/Low/High", bands, 3),
        ]
    lines += [
        "Generation costs excluding loading and reported buffers.",
        "",
        *table("File/Tokens/Unfinished/MiB/Seconds", costs, 1),
    ]
    return lines, kept


def tools():
    panel = trial.experiment().panel(trial.TOOLS)
    if not entry.tools.available(panel):
        return [], None
    baseline = trial.prior.prior.experiment().panel(trial.TOOLS)
    refs = entry.tools.refs()
    docs = {m: refs[m] for m in ("padded", "fit")}
    docs.update(entry.tools.tools_for(baseline, s.REFS))
    docs.update(entry.tools.tools_for(panel, d.ARMS))
    goal = entry.dense_report.teacher()[1]
    moves, costs = [], []
    for m, (_, (_, doc)) in docs.items():
        data = doc["data"]
        costs.append(
            row(
                m,
                f"{sum(data['buffers'].values()):.2f}",
                f"{sum(data[k]['seconds'] for k in ('first', 'second')):.2f}",
            )
        )
    tasks = "search", "reading"
    kept = {
        m: tuple(len(doc[1][0][k] & goal[k]) for k in tasks) for m, doc in docs.items()
    }
    for a, b in comparisons():
        for k in tasks:
            before, after = (docs[m][1][0][k] for m in (a, b))
            moves.append(
                row(a, b, k, len(goal[k]), *entry.retained(before, after, goal[k]))
            )
    return [
        "Independent research with simulated sources. Right request requires the correct source and key. Read counts correct decisions with citations when evidence was supplied.",
        "",
        *entry.tools.action_rows(docs),
        "Changes on the teacher’s searches and readings.",
        "",
        *table(
            "From/To/Task/Teacher/Before/After/Shared/Gained/Lost/Neither", moves, 3
        ),
        "Reported buffers and total generation time across both tasks.",
        "",
        *table("File/MiB/Seconds", costs, 1),
    ], kept


def passed(draws, actions, ref, m):
    if len(draws) != 2:
        raise ValueError("Both draws required")
    return (
        all(
            len(hits[m]) == 2
            and all(x > y for x, y in zip(hits[m], hits[ref], strict=True))
            for hits in draws
        )
        and actions[m][0] > actions[ref][0]
        and actions[m][1] >= actions[ref][1]
    )


def report():
    if not d.READY.is_file() or not s.TEST.is_file():
        return []
    lines = local()
    draws = []
    for name in trial.MODES[:-1]:
        branch, hits = decisions(name)
        lines.extend(branch)
        if name in trial.PRIMARY and hits is not None:
            draws.append(hits)
    report, actions = tools()
    lines.extend(report)
    if len(draws) == 2 and actions is not None:
        for n in s.CUTS:
            ref, joint, _, _ = options(n)
            status = "passed" if passed(draws, actions, ref, joint) else "failed"
            lines.extend(
                [
                    f"{joint} {status} the prespecified comparison against {ref}. These panels are exploratory.",
                    "",
                ]
            )
    return lines
