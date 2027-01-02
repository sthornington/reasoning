"""Publish only aggregate effects and autonomously decoded, restored deployments."""

import dense_three_receipts_inspect as probe
import dense_three_receipts_replay as replay
import dense_three_receipts_report as prior
import dense_three_receipts_step as step
from dense_channel_report import table
from followups import row

b = probe.b
fit, p, t, q = b.fit, b.test, b.t, b.t.q
TITLE = "**Can we remove a fixed preference for the first position?**"
ANCHOR = "can-we-remove-a-fixed-preference-for-the-first-position"


def milestones():
    yield fit.DONE
    yield probe.DONE
    for task in b.TASKS:
        for dev in t.BACKENDS:
            if b.stage(task).arms(dev):
                yield b.stage(task).marker(dev, t.RESTORE)
            if replay.stage(task).arms(dev):
                yield replay.stage(task).marker(dev, t.RESTORE)
            if step.stage(task).arms(dev):
                yield step.stage(task).marker(dev, t.RESTORE)
    for form in p.TEST:
        for mode in q.p.ref.MODES:
            yield p.study().reference(form).marker(mode)


def projections():
    if not probe.DONE.is_file():
        return []
    effects, swaps = [], []
    for dataset, records in probe.checked().items():
        for v in records:
            (
                a,
                form,
                first,
                outside,
                right,
                both,
                gain,
                lost,
                query,
                source,
                control,
                bias,
                absolute,
                response,
                positive,
                lo,
                hi,
            ) = v
            effects.append(
                row(dataset, a, form, first, outside, right, both, gain, lost, lo, hi)
            )
            swaps.append(
                row(
                    dataset,
                    a,
                    form,
                    f"{bias:.3f}",
                    f"{absolute:.3f}",
                    f"{response:.3f}",
                    positive,
                    both,
                    query,
                    source,
                    control,
                )
            )
    return [
        "These CPU measurements use the opening query before any reply. Previous covers the earlier 24 families that prompted the study. Independent uses 24 new families. Each line includes 48 attempts. First means the leading code had the most attention on its first digit. Outside means neither code start won. Both requires the correct source on both sides. Gains and losses compare with late in the same condition. The last columns give a paired 95% interval for the net change.",
        "",
        *table(
            "Cases/Edit/Layout/First/Outside/Right/Both/Gain/Lost/Low/High", effects, 3
        ),
        "Offset is the mean preference for the earlier position across both questions. Absolute takes the magnitude within each family before averaging. Response is the mean score difference favoring the requested position. Positive counts families with a favorable response. Among pairs originally correct in both directions, count reversals after swapping queries, source keys or preceding keys.",
        "",
        *table(
            "Cases/Edit/Layout/Offset/Absolute/Response/Positive/Both/Query/Keys/Preceding",
            swaps,
            3,
        ),
    ]


def records(task, trial=b):
    out = {}
    for d in t.BACKENDS:
        m = trial.stage(task)
        if not m.arms(d) or not m.marker(d, t.RESTORE).exists():
            continue
        trial.checked(task, d, t.RESTORE)
        for a in m.arms(d)[:-1]:
            out[d, a] = trial.checked(task, d, a)
    return out


def common(results, forms):
    """Require the same family and the same requested side in every layout."""
    wins = [prior.sets(results[v][0], q.ROUTE) for v in forms]
    right, pairs = zip(*wins, strict=True)
    return set.intersection(*right), set.intersection(*pairs)


def destinations(cases, outputs):
    """Separate selecting the other item from emitting neither complete number."""
    hit = other = neither = eligible = start = broken = 0
    for i, (case, output) in enumerate(zip(cases, outputs, strict=True)):
        mate = cases[i ^ 1]
        if (
            case.pair != mate.pair
            or case.side == mate.side
            or case.target == mate.target
        ):
            raise ValueError("Unpaired register choices")
        right = q.hit(output, case.target)
        if right:
            hit += 1
        elif q.hit(output, mate.target):
            other += 1
        else:
            neither += 1
        if case.target[0] != mate.target[0]:
            eligible += 1
            if output[0].strip().startswith(case.target[0]):
                start += 1
                broken += int(not right)
    return hit, other, neither, eligible, start, broken


def repeat():
    models = records(b.REPEAT)
    for mode in q.p.ref.MODES:
        values = {}
        for form in p.TEST:
            ref = p.study().reference(form)
            if ref.marker(mode).exists():
                values[form] = ref.checked(mode)
        if values:
            models["120B", mode] = values
    if not models:
        return []
    answers, changes, overlaps, crossed = [], [], [], []
    joint, retention, outputs = [], [], []
    for (d, a), results in models.items():
        for form, x in results.items():
            good, pairs = prior.sets(x[0], q.ROUTE)
            answers.append(
                row(d, a, form, len(x[1]), prior.summary(x)[3], len(good), len(pairs))
            )
            counts = destinations(p.panel(form), x[1])
            if counts[0] != len(good):
                raise ValueError("Disagreement on exact replies")
            outputs.append(row(d, a, form, *counts))
            if d == "120B":
                continue
            if a != b.LATE:
                original = prior.sets(models[d, b.LATE][form][0], q.ROUTE)[1]
                changes.append(row(d, a, form, *prior.order_change(original, pairs)))
            for mode in q.p.ref.MODES:
                teacher = models.get(("120B", mode), {}).get(form)
                if teacher is None:
                    continue
                right, both = prior.sets(teacher[0], q.ROUTE)
                overlaps.append(
                    row(
                        d,
                        a,
                        form,
                        mode,
                        len(right),
                        len(right & good),
                        len(right - good),
                        len(good - right),
                        len(both),
                        len(both & pairs),
                    )
                )
        for name, forms in (
            ("ask first, two", p.TEST[1:4:2]),
            ("ask first, three", p.TEST[1:6:2]),
            ("ask last, three", p.TEST[:6:2]),
            ("both orders, three", p.TEST[:6]),
            ("ask first, four", p.TEST[1::2]),
            ("all eight", p.TEST),
        ):
            if not all(v in results for v in forms):
                continue
            right, pairs = common(results, forms)
            crossed.append(row(d, a, name, len(right), len(pairs)))
            if d == "120B":
                continue
            if a != b.LATE:
                _, before = common(models[d, b.LATE], forms)
                joint.append(row(d, a, name, *prior.order_change(before, pairs)))
            for mode in q.p.ref.MODES:
                teacher = models.get(("120B", mode), {})
                if not all(v in teacher for v in forms):
                    continue
                _, solved = common(teacher, forms)
                retention.append(
                    row(
                        d,
                        a,
                        name,
                        mode,
                        len(solved),
                        len(solved & pairs),
                        len(solved - pairs),
                        len(pairs - solved),
                    )
                )
    return [
        "Independent generation covers 48 requests per layout. The decoder must produce the entire correct number and stop. Reopening the original weights and reproducing their exact output is required before including any student.",
        "",
        *table("Device/Weights/Layout/Starts/Three digits/Right/Pairs", answers, 3),
        "Each reply matches the requested code, the other code or neither. The last three columns use only requests where the first digits differ. Of those, how many started with the requested digit and how many of those starts failed to finish correctly?",
        "",
        *table(
            "Device/Weights/Layout/Right/Other/Neither/Distinct/Right start/Then failed",
            outputs,
            3,
        ),
        "Complete pairs gained and lost against late. Limits resample the 24 families together with both sides.",
        "",
        *table("Device/Edit/Layout/Kept/Gained/Lost/Net/Low/High", changes, 3),
        "These exploratory comparisons require the same decisions to succeed across the first two, three or four phrasings. Each row reuses the same 24 families. The third phrasing uses parallel sentences. The fourth puts numbers before names. All eight requires both orders under every phrasing. The changes count complete families against late with paired 95% intervals. Teacher comparisons use only completed sets of layouts.",
        "",
        *table("Device/Weights/Required/Right/Pairs", crossed, 3),
        *table("Device/Edit/Required/Kept/Gained/Lost/Net/Low/High", joint, 3),
        *table("Device/Weights/Required/Teacher/Pairs/Kept/Lost/Extra", retention, 4),
        *table(
            "Device/Weights/Layout/Teacher/Right/Kept/Lost/Extra/Teacher pairs/Kept pairs",
            overlaps,
            4,
        ),
    ]


def mixed():
    data = records(b.MIXED)
    if not data:
        return []
    summary, reference = [], []
    for (dev, a), values in data.items():
        for form, x in values.items():
            summary.append(row(dev, a, form, *prior.summary(x)))
            for mode in q.p.ref.MODES:
                teacher = q.reference(form).checked(mode)
                for skill in q.TASKS:
                    good, pairs = prior.sets(x[0], skill)
                    first, old = prior.sets(data[dev, b.LATE][form][0], skill)
                    right, both = prior.sets(teacher[0], skill)
                    reference.append(
                        row(
                            a,
                            form,
                            mode,
                            skill,
                            len(right),
                            len(good & right),
                            len(right - good),
                            len(good - first),
                            len(first - good),
                            len(both & pairs),
                            len(old - pairs),
                        )
                    )
    return [
        "The mixed guard uses the earlier prompts, including reading from supplied evidence and earning an observation by choosing a register. Request counts only complete decisions. Gains and losses refer to late, and kept counts refer to the indicated 120B mode.",
        "",
        *table(
            "Device/File/Form/Starts/Empty/Unfinished/Three digits/Open/Copy/Route/Read/Request/Pairs",
            summary,
            3,
        ),
        *table(
            "Weights/Form/Teacher/Skill/Teacher right/Kept/Missing/Gain/Lost/Teacher pairs kept/Earlier pairs lost",
            reference,
            4,
        ),
    ]


def resources():
    costs = []
    for task in b.TASKS:
        for (d, a), results in records(task).items():
            costs.append(
                row(
                    task,
                    d,
                    a,
                    *b.stage(task).cost(a),
                    sum(len(x[1]) + len(x[2]) for x in results.values()),
                    f"{sum(x[5] for x in results.values()):.3f}",
                    f"{max(x[6] for x in results.values()):.1f}",
                )
            )
    return table(
        "Cases/Device/Edit/Parameters/Bytes/Turns/Seconds/Peak RSS MiB", costs, 3
    )


def reread(trial=replay):
    rows, changes, retained, costs = [], [], [], []
    crossed = []
    for task in b.TASKS:
        runs = records(task, trial)
        for (d, a), results in runs.items():
            base = replay.fit.parent(a) if trial is replay else b.LATE
            if task == b.REPEAT and trial is step:
                count = len(results[p.TEST[0]][1]) // 2
                comparisons = {a: results}
                if a == b.LATE:
                    for ref in (step.KEEP, step.SHAM):
                        comparisons[ref] = b.checked(task, d, ref)
                for arm, values in comparisons.items():
                    for group, forms in (
                        ("ask first", p.TEST[1::2]),
                        ("ask last", p.TEST[::2]),
                    ):
                        scores = [prior.sets(values[v][0], q.ROUTE) for v in forms]
                        total = sum(
                            sum(i < count for i, _ in good) for good, _ in scores
                        )
                        pairs = sum(sum(i < count for i in both) for _, both in scores)
                        three, four = [
                            sum(i < count for i in common(values, forms[:k])[1])
                            for k in (3, 4)
                        ]
                        crossed.append(
                            row(d, arm, group, count, total, pairs, three, four)
                        )
            costs.append(
                row(
                    task,
                    d,
                    a,
                    *trial.stage(task).cost(a),
                    sum(len(x[1]) + len(x[2]) for x in results.values()),
                    f"{sum(x[5] for x in results.values()):.3f}",
                    f"{max(x[6] for x in results.values()):.1f}",
                )
            )
            for form, x in results.items():
                cases = len(x[1]) // 2 if task == b.REPEAT else q.SIZES[form]
                skills = (q.ROUTE,) if task == b.REPEAT else q.TASKS
                for kind in skills:
                    good, pairs = prior.sets(x[0], kind)
                    rows.append(
                        row(task, d, a, form, kind, cases, len(good), len(pairs))
                    )
                    if a != base:
                        first, old = prior.sets(runs[d, base][form][0], kind)
                        changes.append(
                            row(
                                task,
                                d,
                                a,
                                form,
                                kind,
                                len(good - first),
                                len(first - good),
                                len(pairs - old),
                                len(old - pairs),
                            )
                        )
                    teacher = (p.study() if task == b.REPEAT else q).reference(form)
                    for mode in q.p.ref.MODES:
                        if not teacher.marker(mode).is_file():
                            continue
                        right, both = prior.sets(teacher.checked(mode)[0], kind)
                        right = {x for x in right if x[0] < cases}
                        both = {i for i in both if i < cases}
                        retained.append(
                            row(
                                task,
                                d,
                                a,
                                form,
                                kind,
                                mode,
                                len(right),
                                len(good & right),
                                len(right - good),
                                len(good - right),
                                len(both),
                                len(pairs & both),
                            )
                        )
    if not rows:
        return []
    title = [
        "**Can a second read recover choices when the question comes last?** [Protocol](ACTIVATIONS.md#can-a-second-read-recover-choices-when-the-question-comes-last).",
        "",
        '<a id="can-a-second-read-recover-choices-when-the-question-comes-last"></a>',
        "",
        "The CPU pilot uses eight of the 24 families. Oldkeys and newkeys repeat the same input with protected weights, then use first-pass or second-pass keys respectively. Oldplain and newplain make the same comparison with the late weights. Changes refer to the corresponding single-pass result on the same device. A repeated read doubles the input token count.",
        "",
    ]
    if trial is step:
        anchor = "does-the-key-edit-help-choose-a-start-and-hurt-the-continuation"
        title = [
            f"**Does the key edit help choose a start and hurt the continuation?** [Protocol](ACTIVATIONS.md#{anchor}).",
            "",
            f'<a id="{anchor}"></a>',
            "",
            "Opening uses the protected keys on just the first token of each reply. Later applies them on subsequent tokens only. Placebo uses shuffled keys on the first token. Other steps use the original keys. Late is the duplicate original and supplies the change baseline. Protect and shuffled use their respective edit throughout, scored on the same families as the crossed runs.",
            "",
            "Right counts requests and Pairs counts complete pairs summed over four phrasings. Three and Four require both answers in each of the first three or all four phrasings of the same family. The CPU pilot reuses eight families.",
            "",
            *table("Device/File/Order/Families/Right/Pairs/Three/Four", crossed, 3),
        ]
    return [
        *title,
        *table("Panel/Device/File/Layout/Skill/Families/Right/Pairs", rows, 5),
        *table(
            "Panel/Device/File/Layout/Skill/Gained/Lost/Pairs gained/Pairs lost",
            changes,
            5,
        ),
        *table(
            "Panel/Device/File/Layout/Skill/Teacher/Right/Kept/Lost/Extra/Teacher pairs/Kept pairs",
            retained,
            6,
        ),
        *table(
            "Panel/Device/File/Parameters/Bytes/Turns/Seconds/Peak RSS MiB", costs, 3
        ),
    ]


def report():
    if not fit.DONE.exists():
        return []
    values = fit.checked()["metrics"]
    metrics = [row(a, *(f"{x:.6f}" for x in values[a])) for a in (b.LATE, *fit.ARMS)]
    return [
        TITLE + f" [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Calibration uses 16 families. Movement measures the Frobenius norm of the weight change. First and span measure residual differences between earlier and later projected keys. Drift measures how much of the question-dependent change was altered. Signal is its remaining size. The last four columns are root mean square values.",
        "",
        *table("File/Movement/First/Span/Drift/Signal", metrics, 1),
        *projections(),
        *repeat(),
        *mixed(),
        *resources(),
        *reread(),
        *reread(step),
    ]
