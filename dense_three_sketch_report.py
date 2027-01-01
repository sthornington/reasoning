"""Separate activation reconstruction from independent answer and tool retention."""

import dense_three_local_report as earlier
import dense_three_sketch_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
prev = earlier.prev
TITLE = "**Should the projection compress the change or the resulting activation?**"
ANCHOR = "should-the-projection-compress-the-change-or-the-resulting-activation"


def milestones():
    yield fit.READY
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)


def training(doc):
    original = fit.local.cut.head(fit.local.cut.FULL).stat().st_size
    n = fit.local.config()["parents"][0]["bytes"]
    rows = []
    for a in fit.ORDER[:-1]:
        u, s, right = doc["held"][a]
        w, v, r = doc["fit"][a]
        size = fit.head(a).stat().st_size
        rows.append(
            row(
                a,
                fit.SIZE[a],
                (size - original - 8) // 4,
                size - original,
                n + size,
                f"{u:.5f}",
                f"{s:.5f}",
                right,
                f"{w:.5f}",
                f"{v:.5f}",
                r,
            )
        )
    return [
        "Training diagnostics from 1,152 prompts. Each fold holds out eight whole scenarios while projecting the already fitted Joint model. State and Signal measure errors relative to the full activation and comparison norms. Same counts matching signs. Fit uses all training prompts. Parameters and Extra count the added projection weights and bytes. Total includes the compact model, adapter and entire output file.",
        "",
        *table(
            "File/Rank/Parameters/Extra/Total/State/Signal/Same/Fit state/Fit signal/Fit same",
            rows,
            1,
        ),
    ]


def transitions(base, hits, direct, long):
    gained, lost = hits - base, base - hits
    return (
        len(long),
        len(hits & long),
        len(long - hits),
        len(gained & long),
        len(lost & long),
        len((gained & long) - direct),
        len((lost & long) - direct),
    )


def longer(qs, direct, total, measure):
    import dense_three_crossed_thinking as exam

    if not exam.DEST.exists():
        return []
    short = exam.data.reference().checked()["rows"]
    slower = exam.stage().checked(exam.EXAM)["rows"]
    if [q.uid for q in exam.requests(qs, short)] != [x[0] for x in slower]:
        raise ValueError("Mismatched inference budgets")
    target = measure(
        [
            [q.uid, text.strip() if done else "", n, done, None]
            for q, (_, text, n, done, *_) in zip(qs, slower, strict=True)
        ]
    )
    rows = [
        row(
            unit,
            a,
            *transitions(total[fit.BASE][unit], hits[unit], direct[unit], target[unit]),
        )
        for unit in ("answer", "both", "all")
        for a, hits in total.items()
    ]
    return [
        "The same student replies against the 120B teacher with a separate reasoning phase and a 768-token limit. Gained and Lost count changes on teacher successes relative to Joint. The last two columns restrict those changes to cases missed by the short-budget teacher. These extra cases are included in the preceding counts.",
        "",
        *table(
            "Unit/File/Long/Kept/Missed/Gained/Lost/Extra gained/Extra lost", rows, 2
        ),
    ]


def logic(p):
    if not trial.marker(p, fit.RESET).exists():
        return []
    fresh = p == trial.CROSS
    data = trial.parent.crossed.cases if fresh else trial.parent.base.fresh
    z = trial.experiment().stage(p)
    z.checked(p, fit.RESET)
    qs = data.questions()
    ref = [
        [
            q.uid,
            text.strip() if done else "",
            n,
            done,
            trial.parent.base.fresh.panel.t.DIRECT,
        ]
        for q, (_, text, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]

    def measure(replies):
        if fresh:
            return earlier.cross.measure(qs, replies)[0]
        return prev.score.score(qs, replies, data.panel.FAMILIES)[1]

    target = measure(ref)
    full, donor, *_ = z.checked(p, fit.BASE)
    cost = isolated(prev.cost)
    cost.trial, cost.gain = z, z.gain
    runtime, rows, signals = [], [], []
    total = {}
    for a in fit.ORDER[:-1]:
        raw, h, sec, rss = z.checked(p, a)
        records = prev.direct.score.bridge.decode(qs, raw)
        total[a] = measure(records)
        signals.append(row(a, *earlier.agreement(raw, h, full, donor)))
        runtime.append(cost.cost(p, a, sec, rss, len(qs)))
    for unit, examples in target.items():
        baseline = total[fit.BASE][unit]
        for a, hits in total.items():
            right = hits[unit]
            kept = right & examples
            rows.append(
                row(
                    unit,
                    a,
                    len(right),
                    len(examples),
                    len(kept),
                    len(examples - kept),
                    len(kept - baseline),
                    len((baseline & examples) - kept),
                    len(baseline - right),
                )
            )
    return [
        ("Relevance test." if fresh else "Earlier transfer problems.")
        + " Separate inference using one saved factorization per run. The full and restored files reproduced Joint exactly. Sign compares with Joint. Same counts exact token records. Error is relative to Joint’s signal norm.",
        "",
        *table("File/Error/Sign/Same", signals, 1),
        "Right includes all cases. Kept, Missed, Gained and Lost refer to teacher successes. Changes compare with Joint. The final column counts all correct Joint decisions lost, including those the teacher missed.",
        "",
        *table(
            "Unit/File/Right/Teacher/Kept/Missed/Gained/Lost/All Joint losses", rows, 2
        ),
        *(longer(qs, target, total, measure) if fresh else []),
        *cost.cost_table(runtime),
    ]


def tools():
    if not trial.marker(trial.TOOLS, fit.RESET).exists():
        return []
    z = trial.experiment().evidence()
    z.checked(fit.RESET)
    baseline = z.checked(fit.BASE)
    old = trial.parent.evidence().checked(fit.local.FULL)
    if baseline[:2] != old[:2] or baseline[4] != old[4]:
        raise ValueError("Full projection changed search or reading")
    teacher = trial.parent.base.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    return [
        "The full control and its restoration matched Joint. Gains and losses are measured on teacher successes relative to Joint.",
        "",
        *table(
            "File/Task/Teacher/Kept/Missed/Gained/Lost",
            [
                prev.cost.relative(a, k, z.checked(a)[0][k], baseline[0][k], teacher[k])
                for a in fit.ORDER[:-1]
                for k in ("search", "reading")
            ],
            2,
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *training(fit.checked()),
        *logic(trial.CROSS),
        *logic(trial.REPLAY),
        *tools(),
    ]
