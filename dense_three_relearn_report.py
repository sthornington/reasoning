"""Report held-out calibration, independent repairs and subsequent losses separately."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_prompt_report as prior
import dense_three_relearn_trial as trial
import dense_three_sketch_report as base
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit = trial.fitted
TITLE = "**Can eight existing rows recover the comparison after a physical cut?**"
ANCHOR = "can-eight-existing-rows-recover-the-comparison-after-a-physical-cut"


def milestones():
    for cut in fit.CUTS:
        yield fit.marker(cut)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)


def calibration(cuts):
    files = trial.source.fit.checked()["files"]
    rows = []
    for cut in cuts:
        doc = fit.checked(cut)
        for a in trial.ORDER[1:-1]:
            state, signal, signs = doc["held"][a]
            guard = doc["weights"].get(a)
            rows.append(
                row(
                    cut,
                    a,
                    files[cut]["parameters"],
                    files[cut]["bytes"] + trial.head(cut, a).stat().st_size,
                    f"{state:.4f}",
                    f"{signal:.4f}",
                    signs,
                    f"{guard[1]:.2e}" if guard else "—",
                )
            )
    return [
        f"Each cut removes groups of {GROUP} channels. Untouched uses the old comparison in the smaller file. State fits all eight inputs to the intact student’s comparison. Signal refines that fit against the resulting signed sum. Output and Cause replace the common value target with a contrast from the 120B teacher’s outputs or a block intervention. Reversed inverts the intervention target on alternating problems.",
        "",
        "Four folds hold out entire scenarios within the 1,152 training prompts. The intact target already saw these prompts. State and Signal are relative errors. Same counts matching signs. Drift is the maximum absolute effect of the final stored edit on 96 fixed command states. Search and reading require independent tests. Parameters cover the model and adapter. Bytes also include the entire output file.",
        "",
        *table("Cut/Edit/Parameters/Bytes/State/Signal/Same/Drift", rows, 2),
    ]


def changes(teacher, original, cut, edited):
    missing = (teacher & original) - cut
    return (
        len(teacher),
        len(teacher & edited),
        len(teacher - edited),
        len((edited - cut) & teacher),
        len((cut - edited) & teacher),
        len(missing),
        len(missing & edited),
        len((edited & teacher) - (original | cut)),
    )


def recovery(cut):
    p = trial.CROSS
    if not trial.marker(p, cut, trial.RESET).exists():
        return []
    z = trial.engine(cut).experiment().stage(p)
    z.checked(p, trial.RESET)
    if (
        z.checked(p, trial.RAW)[:2]
        != trial.source.experiment().stage(p).checked(p, cut)[:2]
    ):
        raise ValueError("Untouched compression changed on replay")
    data = trial.parent.crossed.cases
    qs = data.questions()
    teacher = data.reference().checked()["rows"]
    measure = base.earlier.cross.measure
    target = measure(
        qs,
        [
            [q.uid, text.strip() if done else "", n, done, None]
            for q, (_, text, n, done) in zip(qs, teacher, strict=True)
        ],
    )[0]
    total = {
        a: measure(qs, base.prev.direct.score.bridge.decode(qs, z.checked(p, a)[0]))[0]
        for a in trial.ORDER[:-1]
    }
    rows = []
    for panel, select in (("Full", set), ("Outside", prior.subset)):
        for unit in ("answer", "flip", "both", "all"):
            parts = [
                select(x[unit]) for x in (target, total[trial.BASE], total[trial.RAW])
            ]
            for a in trial.ORDER[1:-1]:
                rows.append(
                    row(panel, unit, a, *changes(*parts, select(total[a][unit])))
                )
    return [
        "Independent generation on the full panel and its 12 scenarios outside the CPU pilots. Each row counts short-budget teacher successes. Gained and Lost compare with the untouched cut. Damage counts intact student successes lost to that cut. Recovered counts the same cases won back. New counts successes missed by both students before repair. Flip requires both decisions when the decisive premise changes, Both requires eight linked answers and All requires all three answer codes.",
        "",
        *table(
            "Panel/Unit/Edit/Teacher/Kept/Missed/Gained/Lost/Damage/Recovered/New",
            rows,
            3,
        ),
    ]


def report():
    cuts = [cut for cut in fit.CUTS if fit.marker(cut).exists()]
    if not cuts:
        return []
    body = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *calibration(cuts),
    ]
    for cut in cuts:
        if not trial.marker(trial.CROSS, cut, trial.RESET).exists():
            continue
        scores = isolated(base)
        scores.trial = trial.engine(cut)
        scores.fit = scores.trial.fit
        body.extend(
            [
                f"**Independent results for {cut}**",
                "",
                *recovery(cut),
                *scores.logic(trial.CROSS),
                *scores.logic(trial.REPLAY),
                *scores.tools(),
            ]
        )
    return body
