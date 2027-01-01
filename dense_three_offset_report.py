"""Report grouped calibration, independent reasoning and evidence retention."""

import dense_three_offset_teacher as teacher
from dense_channel_report import table
from followups import row

trial = teacher.trial
fit, logic = trial.fit, trial.logic
p = logic.profile
TITLE = "**Can four stored rows recover the difference without another prompt?**"


def milestones():
    yield fit.READY
    for panel in (trial.KNOWN, trial.NEW):
        yield trial.marker(panel, fit.RESET)
    yield trial.sessions().marker(fit.RESET)
    yield teacher.DEST


def questions(panel):
    if panel == trial.KNOWN:
        qs = logic.panel.stage().questions()
        return qs, p.direct.teacher_rows(qs)
    qs = trial.data.questions(trial.NEW)
    if not teacher.DEST.is_file():
        return qs, None
    records = teacher.reference().checked()["rows"]
    return qs, [
        [q.uid, text.strip() if end else "", n, end, logic.panel.t.DIRECT]
        for q, (_, text, n, end) in zip(qs, records, strict=True)
    ]


def outcomes(panel):
    if not trial.marker(panel, fit.RESET).is_file():
        return []
    trial.checked(panel, fit.RESET)
    qs, ref = questions(panel)
    performances, costs = [], []
    hits = {}
    styles = {}
    for arm in (("120B",) if ref is not None else ()) + fit.ORDER[:-1]:
        if arm == "120B":
            answers = ref
        else:
            replies, sec, rss = trial.checked(panel, arm)
            answers = p.direct.score.bridge.decode(qs, replies)
            ref0 = fit.deployment(arm)[1]
            size = ref0["bytes"] + trial.HEAD.stat().st_size
            costs.append(
                row(
                    arm,
                    ref0["parameters"],
                    size,
                    *(f"{v:.2f}" for v in trial.buffers(panel, arm)),
                    f"{rss:.1f}",
                    f"{1000 * sec / (len(qs) + len(trial.t.b.d.source.repeats(len(qs)))):.2f}",
                )
            )
        stats, hit = p.direct.score.bridge.scoring.score(
            qs, answers, logic.panel.FAMILIES
        )
        hits[arm] = hit
        styles[arm] = p.profile(qs, answers)
        counts = p.direct.score.counts(hit["both"])
        performances.append(
            row(
                arm,
                stats[1],
                stats[2],
                stats[3],
                stats[5],
                *counts[:4],
                sum(value == "rule" for value in styles[arm].values()),
            )
        )
    label = (
        "Previously studied problems"
        if panel == trial.KNOWN
        else "Independent replication with new entities, quantities and wording"
    )
    return [
        f"{label}. Restoring the earlier adapter reproduced all 1,152 outputs. Rule counts sets that changed only with the instruction. All requires success across all three views.",
        "",
        *table(
            "File/Valid/Correct/Reversals/Four/Familiar/Words/Structure/All/Rule",
            performances,
            1,
        ),
        *(retained(hits, styles, False) if panel == trial.NEW else []),
        *(retained(hits, styles, True) if ref is not None else []),
        "Model and adapter parameter count, full deployment bytes including the unchanged command head, buffers and process RSS in MiB, and milliseconds per request including repeated trials.",
        "",
        *table("File/Params/Bytes/KV/Device/Buffers/RSS/ms", costs, 1),
    ]


def retained(hits, styles, teacher_scope):
    """Keep the whole-panel results when the separate teacher comparison arrives."""
    retention, details = [], []
    for arm in fit.ORDER[:-1]:
        hit = hits[arm]
        for unit in ("answer", "reversal", "both"):
            original = hits[fit.BASE][unit]
            target = hits["120B"][unit] if teacher_scope else None
            retained = hit[unit]
            if target is not None:
                original = original & target
                retained = retained & target
            retention.append(
                row(
                    arm,
                    unit,
                    len(target) if target is not None else "—",
                    len(retained),
                    len(target - retained) if target is not None else "—",
                    len(retained - original),
                    len(original - retained),
                )
            )
        for kind in logic.panel.FAMILIES:
            base = hits[fit.BASE]["both"]
            target = hits["120B"]["both"] if teacher_scope else set(styles[arm])
            k, shared, miss, extra = p.direct.compare(target, hit["both"], kind, None)
            _, _, lost, gain = p.direct.compare(
                base & target, hit["both"] & target, kind, None
            )
            details.append(row(arm, kind, k, shared, miss, extra, gain, lost))
    scope = (
        "Teacher successes define the denominator for each unit. Extra counts correct sets outside those successes."
        if teacher_scope
        else "All problems, including those the teacher missed. A dash means the teacher filter is off."
    )
    return [
        scope
        + " Gains and losses compare with Matched. Both requires four correct answers.",
        "",
        *table("File/Unit/Teacher/Correct in scope/Missed/Gained/Lost", retention, 2),
        *table("File/Family/Sets in scope/Kept/Missed/Extra/Gained/Lost", details, 2),
    ]


def tools():
    s = trial.sessions()
    if not s.marker(fit.RESET).is_file():
        return []
    s.checked(fit.RESET)
    original = trial.earlier.stage().checked(logic.MODEL)
    comparison = logic.native.study.previous.route
    teacher_hits = comparison.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    for arm in fit.ORDER[:-1]:
        result = s.checked(arm)
        if arm == fit.BASE and (result[:2] != original[:2] or result[4] != original[4]):
            raise ValueError("Unstable evidence sessions")
        for group in ("search", "reading"):
            good = teacher_hits[group]
            base = original[0][group] & good
            now = result[0][group] & good
            rows.append(
                row(
                    arm,
                    group,
                    len(good),
                    len(now),
                    len(good - now),
                    len(now - base),
                    len(base - now),
                )
            )
    return [
        "Autonomous evidence sessions. Reinstalling Matched reproduced all 240 sessions.",
        "",
        *table("File/Task/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def report():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    rows = []
    methods = [
        ("original", "—"),
        *((m, str(v)) for m in fit.READERS for v in fit.RIDGES),
    ]
    for i, ((name, ridge), (both, agree, error)) in enumerate(
        zip(methods, doc["scores"], strict=True)
    ):
        rows.append(
            row(
                name,
                ridge,
                both,
                agree,
                f"{error:.4f}",
                "yes" if i == doc["pick"] else "",
            )
        )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-four-stored-rows-recover-the-difference-without-another-prompt). Calibration uses a distinct panel. Each fold holds out one underlying problem from each family in all views. Compare the predicted signal to half the difference between the two prompt signals. Both requires agreement in sign on each side of a pair. This measures agreement with a diagnostic target. Correct task answers are scored separately.",
        "",
        '<a id="can-four-stored-rows-recover-the-difference-without-another-prompt"></a>',
        "",
        *table("Fit/Ridge/Both of 576/Agree of 1152/RMS/Selected", rows, 2),
        *outcomes(trial.KNOWN),
        *outcomes(trial.NEW),
        *tools(),
    ]
