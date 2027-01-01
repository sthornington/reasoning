"""Compare a shared teacher correction to unconstrained edits, including selection."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_tangent_trial as tests
import dense_three_twin_report as paired
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

trial, fit, study = tests.trial, tests.fit, tests.study
f = fit.factors
TITLE = "**Can the teacher change a shared value while keeping the gates fixed?**"
ANCHOR = "can-the-teacher-change-a-shared-value-while-keeping-the-gates-fixed"


def milestones():
    for cut in fit.CUTS:
        yield study.marker(cut)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)


def training(cut):
    grid = study.checked(cut)["scores"]
    model = fit.checked(cut)
    ref = trial.prior.source.fit.checked()["files"][cut]
    size = ref["bytes"] + fit.head(cut, fit.BASE).stat().st_size
    rows = [
        row(k, a, *model["held"][a][k][:5])
        for k in ("total", *fit.data.panel.FAMILIES)
        for a in fit.ORDER[:-1]
    ]
    selection = [row(*key, *counts) for key, counts in zip(f.GRID, grid, strict=True)]
    return [
        f"**{cut}** uses {ref['parameters']:,} model and adapter parameters and {size:,} bytes with the comparison. Each removed group has {GROUP} channels. Maximum change on protected command inputs is {max(x[1] for x in model['files'].values()):.2e}.",
        "",
        *table("Task/Edit/Signs/Flip/Stable/Sets/All", rows, 2),
        "All 72 exploratory settings, including the selected one. Long and direct fit the longer and shorter teacher votes. Margin only pushes weak or incorrect comparisons toward a quarter of the starting RMS magnitude. These rows describe the same scenarios used to select the edit.",
        "",
        *table("Rows/Ridge/Target/Step/Signs/Flip/Stable/Sets/All", selection, 4),
    ]


def compare(name, models, refs):
    rows = []
    for budget, ref in refs.items():
        for u in fit.UNITS:
            teacher = ref[name][u]
            start = models[fit.BASE][u] & teacher
            for a, v in models.items():
                hits = v[u] & teacher
                rows.append(
                    row(
                        budget,
                        u,
                        a,
                        len(v[u]),
                        len(teacher),
                        len(hits),
                        len(teacher - hits),
                        len(hits - start),
                        len(start - hits),
                    )
                )
    return [
        f"**Generated answers for {name}**",
        "",
        *table("Budget/Unit/Edit/Right/Teacher/Kept/Missed/Gained/Lost", rows, 3),
    ]


def families(models, refs):
    rows = []
    for task in fit.data.panel.FAMILIES:
        for u in ("answer", "both", "all"):

            def pick(out, u=u, task=task):
                return {x for x in out[u] if x[0] == task}

            ref = pick(refs["direct"][paired.prior.JOINT])
            base = pick(models[fit.BASE])
            for a, s in models.items():
                result = pick(s)
                rows.append(
                    row(
                        task,
                        u,
                        a,
                        len(result),
                        len(ref),
                        len(ref & result),
                        len(ref - result),
                        *paired.prior.earlier.interval(base, result),
                    )
                )
    return [
        "Paired cases by task. Teacher counts use the direct budget. Change measures absolute count differences from Start with scenario resampling.",
        "",
        *table("Task/Unit/Edit/Right/Teacher/Kept/Missed/Change/Low/High", rows, 3),
    ]


def generation(cut, refs):
    z = isolated(paired)
    z.trial, z.fit = trial, fit
    scores, runtime = {}, []
    for p in trial.WORDS:
        if trial.marker(p, cut, trial.RESET).exists():
            scores[p], rows = z.generated(p, cut)
            runtime.extend(rows)
    if not scores:
        return []
    out = [
        "The starting comparison, text and rollback matched the earlier student. Gained and Lost count changes on teacher successes relative to Start. Paired requires the same cases correct under both wordings.",
        "",
    ]
    if len(scores) == 2:
        x, y = (scores[p] for p in trial.WORDS)
        scores[z.prior.JOINT] = {a: z.prior.joint(x[a], y[a]) for a in x}
        out.extend(families(scores[z.prior.JOINT], refs))
    for name, hits in scores.items():
        out.extend(compare(name, hits, refs))
    out.extend(
        [
            "Memory in MiB. Milliseconds per input include repeats and tracing.",
            "",
            *table("Panel/Edit/KV/Device/Buffers/RSS/ms", runtime, 2),
        ]
    )
    return out


def report():
    done = [c for c in fit.CUTS if study.marker(c).exists()]
    if not done:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "**Selected on the earlier calibration panel.** Four folds held out whole scenarios. The shared update at ridge 0.0001 and step 0.5 was selected after comparing 72 settings. Inspecting the sign assumes the right alphabet. There are 1,536 decisions, 768 relevant and 768 irrelevant pairs, 384 eight-answer sets and 128 groups covering all three codes. Each task has a quarter of those counts. These are internal predictions.",
        "",
        "Start uses the earlier repair. Shared gives all four value rows the same increment, leaving the gates untouched. All, Gates and Values allow separate changes to all eight, the gates or the values respectively. Brief and Student use the same shared rule with direct teacher or student votes. Reverse negates the selected correction. Only generated answers on separate tasks can show whether the edit helps.",
        "",
    ]
    refs = None
    for cut in done:
        out.extend(training(cut))
        if trial.marker(trial.WORDS[0], cut, trial.RESET).exists():
            if refs is None:
                refs = paired.prior.teachers()
            out.extend(generation(cut, refs))
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, trial.RESET).exists():
                trial.verify(p, cut)
                z = isolated(paired.transfer)
                z.trial = trial.engine(cut)
                z.fit = z.trial.fit
                out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out
