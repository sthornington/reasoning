"""Aggregate file savings and decision losses after a real, reloadable width cut."""

import dense_three_narrow_trial as trial
import dense_three_sketch_report as earlier
from dense_action_parent import isolated
from dense_channel_report import table
from dense_switch_fit import response
from followups import row

fit, pilot = trial.fit, trial.pilot
TITLE = "**How did the narrower block behave after export?**"
ANCHOR = "how-did-the-narrower-block-behave-after-export"


def milestones():
    yield fit.READY
    yield pilot.READY
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)


def sizes(doc):
    records = []
    for a in fit.ORDER[:-1]:
        ref = doc["files"][a]
        size = fit.head(a).stat().st_size
        total = ref["bytes"] + size
        saved = (
            doc["files"][fit.BASE]["bytes"] + fit.head(fit.BASE).stat().st_size - total
        )
        records.append(
            row(
                a,
                fit.H if a == fit.BASE else fit.WIDTH,
                ref["parameters"],
                ref["bytes"],
                size,
                total,
                saved,
                f"{doc['drift'].get(a, 0):.4%}",
            )
        )
    return [
        "Parameters count the GGUF model and its adapter. Total bytes also include the complete output file. The correction is stored inside each adapter. Error measures rounding relative to the intended down adapter after folding in the correction. Padded allocates the same rank as the three 128-direction fits with zero extra weights.",
        "",
        *table(
            "File/Width/Parameters/Model plus adapter/Output/Total/Saved/Error",
            records,
            1,
        ),
    ]


def hits(qs, replies):
    if len(qs) != len(replies):
        raise ValueError("Missing pilot answer")
    return {
        i
        for i, (q, (text, done)) in enumerate(zip(qs, replies, strict=True))
        if done and response(q, text) == response(q, q.answer)
    }


def outcomes(qs, replies, parent, target):
    right = hits(qs, replies)
    decoded = [
        response(q, text) if done else 0
        for q, (text, done) in zip(qs, replies, strict=True)
    ]
    invalid = {i for i, value in enumerate(decoded) if not value}
    for kind in sorted({q.kind for q in qs}):
        subset = {i for i, q in enumerate(qs) if q.kind == kind}
        lost = (parent - right) & subset
        yield (
            kind,
            len(right & subset),
            len(target & subset),
            len(right & target & subset),
            sum(decoded[i] > 0 for i in subset),
            len(invalid & subset),
            len(lost & invalid),
            len(lost - invalid),
        )


def cpu():
    if not pilot.READY.exists():
        return []
    pilot.results(fit.RESET)
    qs = [pilot.data.questions()[i] for i in pilot.selection()]
    teacher = pilot.data.reference().checked()["rows"]
    target = hits(qs, [(teacher[i][1], teacher[i][3]) for i in pilot.selection()])
    base, donor, *_ = pilot.results(fit.BASE)
    records, tasks = [], []
    for a in fit.ORDER[:-1]:
        raw, h, sec, rss = pilot.results(a)
        replies = [(s, t[-1] == 2) for t, s in raw]
        right = hits(qs, replies)
        if a == fit.BASE:
            parent = right
        tasks.extend(row(a, *line) for line in outcomes(qs, replies, parent, target))
        n = len(qs) + len(pilot.bridge.d.source.repeats(len(qs)))
        records.append(
            row(
                a,
                len(right),
                len(target),
                len(right & target),
                len(target - right),
                len((right - parent) & target),
                len((parent - right) & target),
                *earlier.earlier.agreement(raw, h, base, donor),
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
    return [
        "CPU pilot on 64 questions. One scenario per task, both choices of relevant evidence, both rules and a single answer code. The same prompts recur in the full test. Restoring the original reproduced every generated token and recorded comparison. Gains and losses count teacher successes relative to the original. Error, matching signs and identical replies compare with that original. RSS is peak host memory in MiB. Time includes tracing and repeats.",
        "",
        *table(
            "File/Right/Teacher/Kept/Missed/Gained/Lost/Error/Sign/Same/RSS/ms",
            records,
            1,
        ),
        "Each task has 16 questions. Invalid includes unfinished replies and replies outside the answer code. The final two columns partition all original successes lost, regardless of teacher agreement.",
        "",
        *table(
            "File/Task/Right/Teacher/Kept/Yes/Invalid/Lost invalid/Lost opposite",
            tasks,
            2,
        ),
    ]


def contrasts():
    p = trial.CROSS
    if not trial.marker(p, fit.RESET).is_file():
        return []
    z = trial.experiment().stage(p)
    z.checked(p, fit.RESET)
    qs = pilot.data.questions()
    teacher = pilot.data.reference().checked()["rows"]
    direct = [
        [q.uid, s, n, done, None]
        for q, (_, s, n, done) in zip(qs, teacher, strict=True)
    ]
    measure = earlier.earlier.cross.measure
    ref = measure(qs, direct)[0]
    totals, rows, comparison = {}, [], []
    for a in fit.ORDER[:-1]:
        records = earlier.prev.direct.score.bridge.decode(qs, z.checked(p, a)[0])
        totals[a], spurious = measure(qs, records)
        for family in pilot.data.panel.FAMILIES:

            def subset(labels, family=family):
                return {k for k in labels if k[0] == family}

            right, target, before, bad = map(
                subset,
                (
                    totals[a]["answer"],
                    ref["answer"],
                    totals[fit.BASE]["answer"],
                    spurious,
                ),
            )
            rows.append(
                row(
                    a,
                    family,
                    len(right),
                    len(target),
                    len(right & target),
                    len(target - right),
                    len((right - before) & target),
                    len((before - right) & target),
                    len(bad),
                )
            )
    for a, b in (
        ("paired128", "plain128"),
        ("paired128", "shuffle128"),
        ("paired128", "paired32"),
        ("paired128", fit.BARE),
        (fit.PAD, fit.BARE),
    ):
        for unit in ("answer", "both", "all"):
            common = ref[unit]
            x, y = totals[a][unit] & common, totals[b][unit] & common
            comparison.append(
                row(
                    a,
                    b,
                    unit,
                    len(common),
                    len(x & y),
                    len(x - y),
                    len(y - x),
                    len(common - (x | y)),
                )
            )
    return [
        "Results by task on the relevance panel. False changes count opposite valid answers to a change in irrelevant evidence.",
        "",
        *table(
            "File/Task/Right/Teacher/Kept/Missed/Gained/Lost/False changes", rows, 2
        ),
        "Head-to-head comparison restricted to teacher successes. Both requires a full set of eight matched decisions. All requires that set across three answer codes.",
        "",
        *table(
            "First/Second/Unit/Teacher/Both students/First only/Second only/Neither",
            comparison,
            3,
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    z = isolated(earlier)
    z.trial, z.fit = trial, fit
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *sizes(fit.checked()),
        *cpu(),
        *z.logic(trial.CROSS),
        *contrasts(),
        *z.logic(trial.REPLAY),
        *z.tools(),
    ]
