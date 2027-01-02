"""Score physical removals after replaying the frozen model, including all controls."""

import random
from types import SimpleNamespace

import dense_three_calendar_report as previous
import dense_three_receipt_report as scores
import dense_three_subset_route as route
import dense_three_subset_sessions as transfer
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

trial = transfer.trial
export, plan, panel = trial.export, trial.plan, trial.panel
TITLE = "**Can simultaneous removals preserve more of the 491 MB student?**"
ANCHOR = "can-simultaneous-removals-preserve-more-of-the-491-mb-student"
sessions = isolated(scores)
sessions.fit = plan
sessions.z = SimpleNamespace(
    **{**vars(transfer), "stage": SimpleNamespace(stage=transfer.stage)}
)


def milestones():
    yield from (export.READY, panel.p.REF, panel.p.DEST)
    for mode in trial.MODES:
        for a in plan.ORDER:
            yield trial.marker(mode, a)
    for p in transfer.PANELS:
        for a in plan.ORDER:
            yield transfer.marker(p, a)
    for a in route.ORDER:
        yield route.marker(a)


def position(tokens, value, expected=1):
    code = [1046 if s == "." else 1045 if s == "-" else 1048 + int(s) for s in value]
    matches = [i for i in range(len(tokens)) if tokens[i : i + len(code)] == code]
    if len(matches) != expected:
        raise ValueError("Ambiguous target location")
    return matches[0]


def signals(q, tokens, trace):
    slot, date, cut, number, card, latent, gate, _ = trace
    month = q["user"].splitlines()[2].split("Sample month ")[1][:7]
    sign, key, amount = q["gold"].split()
    return (
        slot == 2,
        gate >= 0.7,
        slot == 2 and gate >= 0.7,
        date == position(tokens, month, 2),
        cut == position(tokens, f"{q['cutoff'] / 10:.1f}"),
        number == position(tokens, amount),
        card == position(tokens, key),
        latent == (57445 if sign == "YES" else 14089),
    )


def bypass():
    arms = [a for a in route.ORDER if route.marker(a).is_file()]
    if not arms:
        return []
    states, outputs = [], []
    qs = panel.panel()
    for a in arms:
        traces, answers, tokens = route.checked(a)
        if a == plan.RESET:
            continue
        features = [
            signals(q, s, x) for q, s, x in zip(qs, tokens, traces, strict=True)
        ]
        states.append(row(a, *(sum(col) for col in zip(*features, strict=True))))
        for i, label in enumerate(route.ARMS):
            block = answers[i :: len(route.ARMS)]
            hits, values = previous.score(qs, block)
            if not i:
                base = hits
            outputs.append(
                row(
                    a,
                    label,
                    *values[:3],
                    previous.old.paired(hits, 1),
                    len(base - hits),
                    len(hits - base),
                )
            )
    return [
        "Post hoc diagnostic on 192 histories. Before intervening, count requests routed to an answer, controller scores reaching 0.7, and both. Month, Cutoff, Measurement and Card require the correct token location. Latent scores the reader’s internal comparison even if it would never be emitted.",
        "",
        *table(
            "Model/Answer route/Gate open/Both/Month/Cutoff/Measurement/Card/Latent",
            states,
            1,
        ),
        "Replay must reproduce the original replies. Gate opens the controller at every token. Route tells the student all requested records are present. Both combines them. These are diagnostic interventions with supplied evidence. Lost and Gained compare complete replies with Replay.",
        "",
        *table(
            "Model/Intervention/Verdict/Value/Complete/Month pairs/Lost/Gained",
            outputs,
            2,
        ),
        "Intervention rollback verified."
        if plan.RESET in arms
        else "Intervention rollback pending.",
        "",
    ]


def weights():
    plans = plan.checked()
    records = export.checked()["files"]
    rows = []
    for a, v in records.items():
        if a == plan.BASE:
            extra = [0] * 7
        else:
            d = plans[a]
            m, n = plan.EDITS[a]
            peer = plans[(plan.JOINT if m == plan.SINGLE else plan.SINGLE) + str(n)]
            diff = len(set(map(tuple, d["removed"])) - set(map(tuple, peer["removed"])))
            extra = [
                n,
                diff,
                *(
                    f"{value:.5f}"
                    for value in (d["train"][0], d["hold"][0], *d["hold"][1:4])
                ),
            ]
        rows.append(
            row(a, v["parameters"], v["bytes"] + export.head(a).stat().st_size, *extra)
        )
    return table(
        "Model/Parameters/Bytes/Groups removed/Different/Fit/Reserved/Decision/Contrast/Command",
        rows,
        1,
    )


def change(qs, before, hits):
    diffs = [0] * 12
    for i, q in enumerate(qs):
        diffs[q["subject"]] += int(i in hits) - int(i in before)
    rng = random.Random(240871)
    values = sorted(sum(rng.choices(diffs, k=12)) for _ in range(2000))
    return len(before - hits), len(hits - before), sum(diffs), values[49], values[1949]


def replies(mode):
    arms = [a for a in plan.ORDER if trial.marker(mode, a).is_file()]
    if arms != list(plan.ORDER[: len(arms)]):
        raise ValueError("Nonconsecutive runs")
    if not arms:
        return []
    blocks = {a: trial.checked(mode, a) for a in arms}
    new = panel.panel()
    if mode == trial.CPU:
        panels = [("pilot", trial.pilot(new), {})]
    else:
        panels = [
            (label, p.panel(), previous.reference(p, p.panel()))
            for label, p in (
                ("crossed", trial.prior.dev.p),
                ("digit", trial.prior.cap.panel.p),
                ("distractor", panel.p),
            )
        ]
    complete, damage, retention, conditions, costs = [], [], [], [], []
    start = 0
    for name, qs, refs in panels:
        out = {
            a: previous.score(qs, data[start : start + len(qs)])
            for a, (data, _, _) in blocks.items()
            if a != plan.RESET
        }
        start += len(qs)
        base = out[plan.BASE][0]
        for a, (hits, metric) in {**refs, **out}.items():
            complete.append(
                row(name, a, len(qs), *metric[:3], previous.old.paired(hits, 1))
            )
            if name in ("pilot", "distractor"):
                split = len(qs) // 2
                count = sum(not qs[i]["extra"] for i in hits)
                conditions.append(
                    row(
                        a,
                        split,
                        count,
                        len(hits) - count,
                        previous.old.paired(hits, 8 if name == "distractor" else 2),
                    )
                )
            if a in refs:
                continue
            damage.append(row(name, a, "intact", *change(qs, base, hits)))
            for mode_name, (target, _) in refs.items():
                retention.append(
                    row(
                        name,
                        a,
                        mode_name,
                        *scores.metrics.retention(base, hits, target),
                    )
                )
            if a.startswith(plan.SINGLE):
                other = plan.JOINT + str(plan.EDITS[a][1])
                damage.append(row(name, other, a, *change(qs, hits, out[other][0])))
    for a, (items, sec, rss) in blocks.items():
        if len(items) != start:
            raise ValueError("Unscored replies")
        costs.append(row(a, f"{sec:.2f}", f"{rss:.1f}"))
    return [
        (
            "CPU pilot on 48 of the new prompts. Each subject uses one order and instruction."
            if mode == trial.CPU
            else "GPU run on the two earlier panels and the paired addition of an irrelevant record. The 120B references have 24 tokens for direct answers and 768 with deliberation."
        ),
        "",
        *table(
            "Panel/Model/Count/Verdict/Value/Complete/Both requested months",
            complete,
            2,
        ),
        *table("Model/Per condition/Two records/Three records/Both", conditions, 1),
        "Changes count complete replies. The final two columns give a 95% interval from 2,000 resamples of the 12 name families. The comparison to Single uses the same layer widths as Joint.",
        "",
        *table("Panel/Model/Against/Lost/Gained/Change/Low/High", damage, 3),
        *table(
            "Panel/Model/Teacher/Right/Teacher right/Kept/Missed/Shared lost/Teacher gains/Lost/Gained",
            retention,
            3,
        ),
        "Times and peak process memory include repeats. "
        + ("Rollback verified." if plan.RESET in blocks else "Rollback pending."),
        "",
        *table("Model/Seconds/RSS MiB", costs, 1),
    ]


def report():
    if not export.READY.is_file():
        return []
    lines = [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Starting from Link, freeze all decision weights and the first block. Select whole groups of 256 feed-forward channels from the other twelve blocks. Joint prices simultaneous removals. Single ranks one group at a time using its individual response cost. Different counts groups unique to that selection at the same budget.",
        "",
        "Parameters count body and adapter. Bytes include the decision file and exclude the runtime. Fit and Reserved sum each layer’s worst normalized squared response error over seven activation measurements. Decision, Contrast and Command show three reserved components. These estimates use archived states from before earlier cuts.",
        "",
        *weights(),
        *(line for mode in trial.MODES for line in replies(mode)),
        *bypass(),
    ]
    for p, fn in zip(
        transfer.PANELS, (sessions.searches, sessions.reasoning), strict=True
    ):
        if transfer.marker(p, plan.RESET).is_file():
            lines.extend(fn())
        else:
            lines.extend([f"Transfer and rollback pending for {p}.", ""])
    return lines
