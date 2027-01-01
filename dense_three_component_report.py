"""Track interference in the training folds and teacher retention after export."""

import dense_three_component_trial as trial
import dense_three_crossed_report as cross
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fit
prev = fit.prior.tx.previous
TITLE = "**Does separating the four teacher contributions preserve more decisions?**"
ANCHOR = "does-separating-the-four-teacher-contributions-preserve-more-decisions"


def milestones():
    yield fit.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def diagnostics(doc):
    rows = []
    for k in fit.KINDS:
        strength, share, *sizes = doc["matrix"][k]
        rows.append(
            row(
                k,
                f"{strength:.4f}",
                f"{share * 100:.2f}%",
                *(f"{x:.4f}" for x in sizes),
            )
        )
    return [
        "Ridge on four held-out training folds. Teacher is the root mean square change in preference from block 65. Share is the fraction of total squared preference. The last four columns measure the root mean square effect each training task contributed to the student’s mean value on the indicated held-out task. These effects exclude the shared correction.",
        "",
        *table("Test task/Teacher/Share/Parcel/Inventory/Order/Route", rows, 1),
        "Four folds with scaling learned inside each fold. Sign is agreement with the teacher on 1,152 inputs. Order compares the two evidence states after averaging across instructions and codes. All requires all twelve signs. The last four columns count individual agreements out of 288 per task.",
        "",
        *table(
            "Fit/Sign/Order/All/Parcel/Inventory/Order task/Route",
            [row(a, *doc["cv"][a]) for a in fit.ORDER[:-1]],
            1,
        ),
        "All five files reproduce Ridge outside four existing value rows. Norm is the length of the shared update. Rounding is the largest relative row error. Drift measures the largest absolute change on 1,128 training command states after storage.",
        "",
        *table(
            "File/Norm/Rounding/Drift",
            [row(k, *(f"{x:.6f}" for x in doc["checks"][k])) for k in fit.EDITS],
            1,
        ),
    ]


def logic(panel):
    if not trial.marker(panel, fit.RESET).exists():
        return []
    other = panel == trial.CROSS
    data = trial.crossed.cases if other else fit.fresh
    z = trial.experiment(panel).stage()
    original = trial.crossed.stage() if other else trial.base.stage()
    z.checked(panel, fit.RESET)
    if z.checked(panel, fit.BASE)[:2] != original.checked(panel, fit.BASE)[:2]:
        raise ValueError("Ridge did not reproduce")
    qs = data.questions()
    teacher = [
        [q.uid, t.strip() if done else "", n, done, fit.fresh.panel.t.DIRECT]
        for q, (_, t, n, done) in zip(
            qs, data.reference().checked()["rows"], strict=True
        )
    ]
    cost = isolated(prev.cost)
    cost.trial, cost.gain = z, z.gain
    answers = {prev.TEACHER: teacher}
    measures = {}
    runtime = []
    for a in fit.ORDER[:-1]:
        records, _, sec, rss = z.checked(panel, a)
        runtime.append(cost.cost(panel, a, sec, rss, len(qs)))
        answers[a] = prev.direct.score.bridge.decode(qs, records)
    title = "Matched relevance changes" if other else "Earlier transfer problems"
    rows = []
    for kind in ("all", *fit.KINDS):
        for arm, records in answers.items():
            if other:
                hits = cross.measure(qs, records)[0]
                measures[arm] = {
                    k: {i for i in v if kind == "all" or i[0] == kind}
                    for k, v in hits.items()
                }
            else:
                measures[arm] = prev.score.score(
                    qs, records, fit.KINDS if kind == "all" else [kind]
                )[1]
        for unit, target in measures[prev.TEACHER].items():
            before = target & measures[fit.BASE][unit]
            for arm in fit.ORDER[:-1]:
                hit = measures[arm][unit]
                kept = hit & target
                rows.append(
                    row(
                        kind,
                        unit,
                        arm,
                        len(hit),
                        len(target),
                        len(kept),
                        len(target - kept),
                        len(kept - before),
                        len(before - kept),
                    )
                )
    return [
        title
        + ". Gains and losses compare with Ridge among the 120B teacher’s successes. Right includes successes outside that set. Reopening Ridge reproduced every comparison and reply.",
        "",
        *table("Task/Unit/File/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3),
        *cost.cost_table(runtime),
    ]


def tools():
    if not trial.marker(trial.TOOLS, fit.RESET).exists():
        return []
    z = trial.experiment(trial.TOOLS).evidence().stage(True)
    z.checked(fit.RESET)
    baseline = z.checked(fit.BASE)
    old = trial.base.evidence().stage(True).checked(fit.BASE)
    if baseline[:2] != old[:2] or baseline[4] != old[4]:
        raise ValueError("Ridge tool histories changed")
    teacher = trial.base.prior.control.logic.native.study.previous.route.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    return [
        "Independent search and reading with the restored Ridge control. Compare gains and losses on teacher successes.",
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
    if not fit.READY.is_file():
        return []
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *diagnostics(fit.checked()),
        *logic(trial.REPLAY),
        *logic(trial.CROSS),
        *tools(),
    ]
