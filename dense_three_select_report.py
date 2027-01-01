"""Separate a five-row readout from a change to the previous eight-row repair."""

import dense_three_margin_report as previous
import dense_three_select_trial as study
from dense_channel_report import table
from followups import row

fit, trial, paired = study.fit, study.trial, previous.paired
TITLE = "**Can the student learn the two records and the choice between them?**"
ANCHOR = "can-the-student-learn-the-two-records-and-the-choice-between-them"


def milestones():
    for c in fit.CUTS:
        yield fit.marker(c)
        for p in trial.PANELS:
            yield trial.marker(p, c, fit.RESET)
        for p in study.exam.PANELS:
            yield study.fresh.marker(p, c, fit.RESET)


def calibration(c):
    data = fit.checked(c)
    ref = trial.prior.source.fit.checked()["files"][c]
    files = [
        row(
            a,
            n,
            n * fit.W,
            fit.head(c, a).stat().st_size,
            ref["bytes"] + fit.head(c, a).stat().st_size,
        )
        for a, n in zip(fit.METHODS, (8, 5, 13, 13, 13), strict=True)
    ]
    stats = [
        row(task, a, *data["scores"][a][task][:13])
        for task in fit.TASKS
        for a in fit.METHODS
    ]
    return [
        f"**{c}** has {ref['parameters']:,} model and adapter parameters. The comparison is stored separately. Rows and coefficients count the final input projections. File includes the entire comparison, Total adds the model and adapter. These counts exclude the executable. The largest absolute projection of a new row on the protected command inputs is {data['drift']:.2e}. Only replaces the original output, so a small projection alone cannot establish command preservation.",
        "",
        *table("Edit/Rows/Coefficients/File bytes/Total bytes", files, 1),
        *table(
            "Task/Edit/Right/Flip/Stable/Sets/Codes/Intact/Kept/Gained/Lost/Rose/Ordered/Zero/Centered",
            stats,
            2,
        ),
    ]


def matched(before, after, teacher, task="total"):
    """Keep all outcomes with the same scenario together and sample within task."""
    from collections import Counter
    from random import Random

    tasks = fit.TASKS[1:] if task == "total" else (task,)

    def take(hits):
        return {x for x in hits if x[0] in tasks}

    old, new, ref = (take(x) for x in (before, after, teacher))
    gained, lost = (new - old) & ref, (old - new) & ref

    def grouped(keys):
        return Counter(k[:2] for k in keys)

    pos, neg = grouped(gained), grouped(lost)
    strata = [[pos[t, i] - neg[t, i] for i in range(8)] for t in tasks]
    delta = [v for group in strata for v in group]
    if sum(delta) != len(gained) - len(lost) or len(ref & old) + sum(delta) != len(
        ref & new
    ):
        raise ValueError("Unmatched scenario gains")
    rng = Random(711250)
    draws = sorted(
        sum(sum(rng.choices(row, k=8)) for row in strata) for _ in range(4000)
    )
    return [
        len(new),
        len(ref),
        len(old & ref),
        len(new & ref),
        len(ref - new),
        len(gained),
        len(lost),
        sum(delta),
        draws[99],
        draws[3899],
        sum(x > 0 for x in delta),
        sum(x < 0 for x in delta),
    ]


def retention(scores, refs):
    rows = []
    for panel, models in scores.items():
        for task in fit.TASKS:
            for unit in ("answer", "both"):
                target = refs["direct"][panel][unit]
                for left, right in [
                    (fit.FULL, fit.ONLY),
                    (fit.FULL, fit.PLUS),
                    (fit.NONE, fit.PLUS),
                    (fit.WRONG, fit.PLUS),
                ]:
                    summary = matched(
                        models[left][unit], models[right][unit], target, task
                    )
                    rows.append(row(panel, task, unit, left, right, *summary))
    return [
        "Teacher successes gained and lost in separate comparisons. Right counts all successes of the second model. Before and After count successes in common with the short-budget teacher. Low and High are exploratory 95% intervals on the net change from 4,000 resamples of the eight scenarios within each task. Up and Down count scenarios with a positive or negative net change. Each total includes 32 scenarios.",
        "",
        *table(
            "Panel/Task/Unit/From/To/Right/Teacher/Before/After/Missed/Gained/Lost/Net/Low/High/Up/Down",
            rows,
            5,
        ),
    ]


def contrasts(z, p, qs):
    """Measure an identical change in evidence with each record requested in turn."""
    index = paired.words.data.prior.pairs(qs)
    only, combined, neutral, mirrored = [z.checked(p, a)[1] for a in fit.EDITS]
    term = [(x - y) / 2 for x, y in zip(combined, mirrored, strict=True)]
    rows = []
    for task in fit.TASKS[1:]:
        for name, values in (
            ("choice term", term),
            (fit.ONLY, only),
            (fit.NONE, neutral),
            (fit.PLUS, combined),
            (fit.WRONG, mirrored),
        ):
            gain, spill, wins = paired.graph.contrasts(index, values, task)
            rows.append(row(p, task, name, f"{gain:.5f}", f"{spill:.5f}", wins))
    return rows


def wording(c):
    scores, runtime, trace = {}, [], []
    for p in trial.WORDS:
        if not trial.marker(p, c, fit.RESET).exists():
            continue
        error = study.verify(p, c)
        z = study.stage(p, c)
        qs = paired.words.data.questions()[paired.words.data.section(p)]
        trace.extend(contrasts(z, p, qs))
        scores[p] = {}
        for a in fit.ORDER[:-1]:
            raw, _, sec, rss = z.checked(p, a)
            scores[p][a] = paired.words.measure(qs, paired.bridge.decode(qs, raw))[0]
            n = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
            runtime.append(
                row(
                    p,
                    a,
                    *(f"{v:.2f}" for v in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * sec / n:.2f}",
                    f"{error:.2e}",
                )
            )
    if not scores:
        return []
    refs = paired.words.teachers()
    out = [
        "Generated replies on earlier scenarios. The training formats and earlier results influenced design. The starting repair and rollback matched. Gained and Lost count changes on teacher successes relative to Start. Error checks the addition and sign reversal identities on all native traces for the panel. Memory is in MiB and milliseconds per prompt include repeats.",
        "",
    ]
    if len(scores) == 2:
        scores[paired.words.JOINT] = paired.combine(scores, trial.WORDS)
        out.extend(paired.old.families(scores[paired.words.JOINT], refs))
    for p, v in scores.items():
        out.extend(paired.old.compare(p, v, refs))
    out.extend(retention(scores, refs))
    out.extend(
        [
            "The choice term is half of Plus minus Opposite on the native traces. Change a fact while asking about the affected record and again while asking about the other record. Relevant is the mean signed response aligned with the correct change. Other is the mean absolute response to the irrelevant change. Wins counts relevant responses larger than the absolute irrelevant response out of 192 contrasts.",
            "",
            *table("Panel/Task/Signal/Relevant/Other/Wins", trace, 3),
        ]
    )
    out.extend(table("Panel/Edit/KV/Device/Buffers/RSS/ms/Error", runtime, 2))
    return out


def report():
    cuts = [c for c in fit.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Four repeats the earlier comparison. Only replaces it with five projections of the same block 13 state. Plus adds the five projections’ result to Four. Neutral sets the predicted record choice to zero. Opposite reverses it. All operate at the first generated token. These tests change the decoder calculation as well as the learned weights.",
        "",
        "Internal checks hold out whole scenarios. A success requires the right sign under all four descriptions, with the alphabet supplied. Each task has 384 decisions, 192 reversals, 192 stable pairs, 96 sets of eight and 32 groups across three answer codes. Intact counts wider student successes under the first description, Kept measures how many the signs retain in all four descriptions, and Gained and Lost compare with Four. Rose, Ordered, Zero and Centered use the preceding quartet diagnostic. Centered needs all four alternatives.",
        "",
    ]
    for c in cuts:
        out.extend(calibration(c))
        out.extend(wording(c))
        out.extend(
            previous.independent(
                c,
                study,
                "The five-row intervention also passed the native reversal check.",
            )
        )
    return out
