"""Independent retention on paired, previously unseen descriptions of the same tasks."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_relearn_report as earlier
import dense_three_wording_trial as trial
from dense_channel_report import table
from followups import row

data = trial.data
measure = earlier.base.earlier.cross.measure
UNITS = ("answer", "flip", "stable", "both", "all")
TITLE = "**Does the repaired comparison survive a change of wording?**"
ANCHOR = "does-the-repaired-comparison-survive-a-change-of-wording"
JOINT = "paired"


def milestones():
    yield data.READY
    yield data.DEST
    for p in data.PANELS:
        yield trial.marker(p, trial.RESET)
    yield trial.DEST


def joint(x, y):
    if set(x) != set(y):
        raise ValueError("Unmatched outcomes")
    return {k: x[k] & y[k] for k in x}


def by_wording(answers):
    scores = {}
    for p in data.PANELS:
        sl = data.section(p)
        scores[p] = measure(data.questions()[sl], answers[sl])[0]
    scores[JOINT] = joint(scores[data.PLAIN], scores[data.SHIFT])
    return scores


def teachers():
    direct = data.reference().checked()["rows"]
    qs = data.questions()
    requests = trial.deliberation().prompts(trial.slower.EXAM)

    def read(rows):
        if [x.uid for x in requests] != [r[0] for r in rows]:
            raise ValueError("Teacher identities changed")
        return by_wording(
            [
                [q.uid, text.strip() if done else "", n, done, None]
                for q, (_, text, n, done, *_) in zip(qs, rows, strict=True)
            ]
        )

    out = {"direct": read(direct)}
    if trial.DEST.exists():
        out["long"] = read(trial.deliberation().checked(trial.slower.EXAM)["rows"])
    return out


def students(p):
    z = trial.stage(p)
    intact = z.checked(p, trial.BASE)
    if z.checked(p, trial.RESET)[:2] != intact[:2]:
        raise ValueError("Changed original on rollback")
    qs = data.questions()[data.section(p)]
    scores, runtime = {}, []
    for a in trial.ORDER[:-1]:
        records, h, sec, rss = z.checked(p, a)
        scores[a] = measure(
            qs, earlier.base.prev.direct.score.bridge.decode(qs, records)
        )[0]
        ref = z.fit.deployment(a)[1]
        count = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
        runtime.append(
            row(
                p,
                a,
                ref["parameters"],
                ref["bytes"] + z.fit.head(a).stat().st_size,
                *(f"{v:.2f}" for v in z.buffers(p, a)),
                f"{rss:.1f}",
                f"{1000 * sec / count:.2f}",
                *earlier.base.earlier.agreement(records, h, *intact[:2]),
            )
        )
    return scores, runtime


def reference(a):
    cut, _ = trial.identity(a)
    return cut + "-" + trial.RAW


def compare(p, models, targets):
    rows = []
    for budget, t in targets.items():
        for unit in UNITS:
            teach = t[p][unit]
            intact = models[trial.BASE][unit]
            for a, scores in models.items():
                baseline = models[reference(a)][unit]
                result = scores[unit]
                rows.append(
                    row(
                        budget,
                        unit,
                        a,
                        len(result),
                        *earlier.changes(teach, intact, baseline, result),
                        len((intact & teach) - result),
                    )
                )
    return [
        f"**Results for {p}**",
        "",
        "Right counts all correct cases. Kept and Missed refer to teacher successes. Gained and Lost compare with the corresponding untouched cut. For the intact student this comparison uses the 565.48 MB final-position cut. Damage counts teacher successes that the intact student solved and the cut lost. Recovered counts those cases won back. New counts successes missed by both intact and untouched students. Last counts teacher successes preserved by the intact student but missed here.",
        "",
        *table(
            "Budget/Unit/Model/Right/Teacher/Kept/Missed/Gained/Lost/Damage/Recovered/New/Last",
            rows,
            3,
        ),
    ]


def families(models, targets):
    rows = []
    for kind in data.prior.panel.FAMILIES:
        for unit in ("answer", "both", "all"):

            def pick(out, kind=kind, unit=unit):
                return {k for k in out[unit] if k[0] == kind}

            gold = pick(targets["direct"][JOINT])
            orig = pick(models[trial.BASE])
            for a, scores in models.items():
                initial = pick(models[reference(a)])
                right = pick(scores)
                rows.append(
                    row(
                        kind,
                        unit,
                        a,
                        len(right),
                        len(gold),
                        len(gold & right),
                        len(gold - right),
                        len(orig - right),
                        *earlier.interval(initial, right),
                    )
                )
    return [
        "Per-task scores require success on both wordings. Teacher, Kept and Missed use the direct teacher. Original losses includes all intact successes missed by this student. Change compares absolute correct counts against the untouched cut. Low and High are the central 95% of changes from resampling eight whole scenarios per task, keeping the two wordings together.",
        "",
        *table(
            "Task/Unit/Model/Right/Teacher/Kept/Missed/Original losses/Change/Low/High",
            rows,
            3,
        ),
    ]


def report():
    if not data.READY.exists():
        return []
    n = len(data.checked())
    body = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"All {n:,} prompts were sealed after freezing the edits. Replica uses new scenarios with familiar wording. Reword describes the same problems differently. Paired requires the identical case correct in both wordings. Each cut removes groups of {GROUP} channels. No tools, gold answers or donor comparisons enter generation.",
        "",
        "The primary comparison is the signed-sum repair against the untouched 565.48 MB final-position cut on complete direct teacher sets across both wordings. Flip and Stable measure two-sided decisions for relevant and irrelevant changes. Both requires all eight linked answers and All requires consistency across all three codes.",
        "",
    ]
    if not data.DEST.exists():
        return body
    refs = teachers()
    body.extend(
        [
            "Teacher counts with a direct 24-token answer or an extended reasoning allowance of 768 tokens.",
            "",
            *table(
                "Budget/Panel/Answers/Flip/Stable/Both/All",
                [
                    row(k, p, *(len(scores[u]) for u in UNITS))
                    for k, t in refs.items()
                    for p, scores in t.items()
                ],
                2,
            ),
        ]
    )
    scores, runtime = {}, []
    for p in data.PANELS:
        if trial.marker(p, trial.RESET).exists():
            scores[p], rows = students(p)
            runtime.extend(rows)
    if len(scores) == len(data.PANELS):
        paired = {
            a: joint(scores[data.PLAIN][a], scores[data.SHIFT][a])
            for a in trial.ORDER[:-1]
        }
        body.extend(compare(JOINT, paired, refs))
        body.extend(families(paired, refs))
    for p, models in scores.items():
        body.extend(compare(p, models, refs))
    if runtime:
        body.extend(
            [
                "The original replies and signals reproduced after rollback. Parameters include model and adapter. Bytes include the output file. Memory is in MiB and time includes repeats and tracing. Error, matching signs and exact token records compare against the intact student.",
                "",
                *table(
                    "Panel/Model/Parameters/Bytes/KV/Device/Buffers/RSS/ms/Error/Signs/Exact",
                    runtime,
                    2,
                ),
            ]
        )
    return body
