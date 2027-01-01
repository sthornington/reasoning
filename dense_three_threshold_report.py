"""Separate response format, threshold sensitivity, binding and teacher conservation."""

from collections import Counter

import dense_three_boundary_score as score
import dense_three_boundary_teacher as teacher
import dense_three_offset_report as offset
from dense_channel_report import table
from followups import row

trial = teacher.trial
gain, prior = trial.gain, trial.prior
TITLE = "**Can the student tell when a change should matter?**"
REF = "120B"


def milestones():
    yield gain.READY
    for panel in trial.ARMS:
        yield trial.marker(panel, gain.RESET)
    yield teacher.DEST


def relative(label, unit, current, base, teacher_hits):
    if teacher_hits is None:
        return row(
            label,
            unit,
            "—",
            len(current),
            "—",
            len(current - base),
            len(base - current),
        )
    a, b = base & teacher_hits, current & teacher_hits
    return row(
        label,
        unit,
        len(teacher_hits),
        len(b),
        len(teacher_hits - b),
        len(b - a),
        len(a - b),
    )


def reasoning():
    movements, blocks, extra, costs = [], [], [], []
    views = []
    bridge = offset.p.direct.score.bridge
    for panel in (trial.prior.KNOWN, trial.REPEAT):
        if not prior.marker(panel, gain.RESET).is_file():
            continue
        prior.checked(panel, gain.RESET)
        qs, ref = offset.questions(panel)
        target = (
            None
            if ref is None
            else bridge.scoring.score(qs, ref, trial.logic.panel.FAMILIES)[1]
        )
        data = {}
        for arm in (gain.BASE, gain.CENTER):
            data[arm] = prior.checked(panel, arm)[0]
        if panel == trial.REPEAT and trial.marker(panel, gain.RESET).is_file():
            trial.checked(panel, gain.RESET)
            for arm in trial.ARMS[panel][:-1]:
                items, _, sec, rss = trial.checked(panel, arm)
                data[arm] = items
                costs.append(cost(panel, arm, sec, rss, len(qs)))
        for arm, items in data.items():
            replies = bridge.decode(qs, items)
            valid = score.valid_keys(qs, replies)
            _, hits = bridge.scoring.score(qs, replies, trial.logic.panel.FAMILIES)
            if arm == gain.BASE:
                original, baseline = hits, valid
                continue
            transitions = score.transitions(
                original["answer"], hits["answer"], baseline, valid
            )
            movements.append(
                row(
                    panel,
                    arm,
                    len(valid),
                    len(hits["answer"]),
                    len(hits["both"]),
                    *transitions,
                )
            )
            for key in ("answer", "both"):
                blocks.append(
                    row(panel, arm, key, *score.blocks(qs, original[key], hits[key]))
                )
                if target is not None:
                    before = original[key] & target[key]
                    after = hits[key] & target[key]
                    blocks.append(
                        row(
                            panel,
                            arm,
                            "teacher " + key,
                            *score.blocks(qs, before, after),
                        )
                    )
            if target is not None:
                for view in trial.logic.panel.VIEWS:
                    keys = {k for k in target["both"] if k[0].split("-")[1] == view}
                    left = original["both"] & keys
                    right = hits["both"] & keys
                    views.append(
                        row(
                            panel,
                            arm,
                            view,
                            len(keys),
                            len(left),
                            len(right),
                            len(right - left),
                            len(left - right),
                        )
                    )
            if arm in (gain.LOUD, gain.RESCALE):
                for key in ("answer", "reversal", "both"):
                    extra.append(
                        relative(
                            arm,
                            key,
                            hits[key],
                            original[key],
                            target[key] if target else None,
                        )
                    )
    if not movements:
        return []
    lines = [
        "Compare independent answers with Matched on each 1,152-question panel. Fixed and Spoiled count gains and losses where both replies were valid. Recovered counts invalid to correct, and Broken counts correct to invalid. Four requires all four combinations of instruction and evidence. These totals include every problem.",
        "",
        *table(
            "Panel/File/Valid/Correct/Four/Fixed/Spoiled/Recovered/Broken", movements, 2
        ),
        "Count each of the 32 underlying problems once. Combine all views and codes first. Min and Max are the smallest and largest score changes on one problem. Both counts complete sets of four.",
        "",
        *table("Panel/File/Unit/Better/Equal/Worse/Min/Max", blocks, 3),
    ]
    if views:
        lines.extend(
            [
                "Within complete sets the teacher solved, by presentation. Teacher rows above also restrict the comparison to teacher successes. Problems with none count as ties.",
                "",
                *table("Panel/File/View/Teacher/Matched/Edited/Gained/Lost", views, 3),
            ]
        )
    if extra:
        lines.extend(
            [
                "Amplified files on the replication. The comparison is with Matched within teacher successes when available. A dash for Teacher means the comparison still includes all questions. Restoring Matched reproduced its replies and signals.",
                "",
                *table("File/Unit/Teacher/Kept/Missed/Gained/Lost", extra, 2),
                *cost_table(costs),
            ]
        )
    return lines


def cost(panel, arm, sec, rss, n):
    ref = trial.fit.deployment(gain.adapter(arm))[1]
    total = ref["bytes"] + gain.head(arm).stat().st_size
    time = 1000 * sec / (n + len(trial.t.b.d.source.repeats(n)))
    return row(
        panel,
        arm,
        ref["parameters"],
        total,
        *(f"{v:.2f}" for v in trial.buffers(panel, arm)),
        f"{rss:.1f}",
        f"{time:.2f}",
    )


def cost_table(costs):
    return [
        "Model and adapter parameters. File bytes include the command head and output vector. Buffers and RSS are MiB. Time per request includes repeated measurements and tracing.",
        "",
        *table("Panel/File/Params/Bytes/KV/Device/Buffers/RSS/ms", costs, 2),
    ]


def cross():
    panel = trial.CROSS
    if not trial.marker(panel, gain.RESET).is_file():
        return []
    trial.checked(panel, gain.RESET)
    qs = trial.cases.questions()
    scores = {}
    if teacher.DEST.is_file():
        result = teacher.reference().checked()["rows"]
        scores[REF] = score.comparisons(
            qs, [text if done else "" for _, text, _, done in result]
        )
    obs, costs, totals, shared = [], [], [], []
    for arm in trial.ARMS[panel][:-1]:
        replies, signal, sec, rss = trial.checked(panel, arm)
        costs.append(cost(panel, arm, sec, rss, len(qs)))
        texts = [text if tok[-1] == 2 else "" for tok, text in replies]
        scores[arm] = score.comparisons(qs, texts)
        for kind, (n, right, select, target, noise) in score.sensitivity(
            qs, signal
        ).items():
            obs.append(
                row(arm, kind, n, right, select, f"{target:.4f}", f"{noise:.4f}")
            )
    for arm, data in scores.items():
        for kind, tests in data.items():
            for label, states in tests.items():
                hist = Counter(states.values())
                tag = f"{kind} {label}"
                totals.append(
                    row(
                        arm,
                        tag,
                        len(states),
                        *(
                            hist[s]
                            for s in ("correct", "invalid", "inconsistent", "wrong")
                        ),
                    )
                )
                if arm != REF and REF in scores:

                    def hits(name, family=kind, metric=label):
                        return {
                            key
                            for key, v in scores[name][family][metric].items()
                            if v == "correct"
                        }

                    shared.append(
                        relative(arm, tag, hits(arm), hits(gain.BASE), hits(REF))
                    )
    lines = [
        "New numerical controls. Matched reproduced every reply and signal on restoration. Flip requires two correct and different answers. Stable and Irrelevant require two correct and equal answers. Invalid takes precedence. Inconsistent counts valid pairs that changed when they should stay fixed or stayed fixed when they should change. Wrong includes all remaining errors. Eight middle requires both requested names and all four quantity combinations at the middle threshold. Units overlap.",
        "",
        *table("File/Condition/Total/Correct/Invalid/Inconsistent/Wrong", totals, 2),
        "Middle thresholds only. Right counts changes of the upstream signal in the expected direction when the requested quantity rises. Selective requires that change to exceed the mean absolute effect of changing the other quantity at the two requested amounts. Target and Other are medians. Changing the readout left upstream signals unchanged.",
        "",
        *table("File/Family/Pairs/Right/Selective/Target/Other", obs, 2),
    ]
    if shared:
        lines.extend(
            [
                "Compare gains and losses with Matched only within the 120B teacher’s correct answers, pairs and sets.",
                "",
                *table("File/Condition/Teacher/Kept/Missed/Gained/Lost", shared, 2),
            ]
        )
    else:
        lines.extend(["The direct teacher comparison is pending.", ""])
    return [*lines, *cost_table(costs)]


def tools():
    if not trial.marker(trial.TOOLS, gain.RESET).is_file():
        return []
    s = trial.sessions()
    s.checked(gain.RESET)
    prior.sessions().checked(gain.RESET)
    comparison = trial.logic.native.study.previous.route
    reference = comparison.tools.control.depth.s.source.previous.mm.entry.dense_report.teacher()[
        1
    ]
    rows = []
    for arm in trial.ARMS[trial.TOOLS][:-1]:
        result = s.checked(arm)
        if arm in (gain.BASE, gain.CENTER):
            old = prior.sessions().checked(arm)
            if result[:2] != old[:2] or result[4] != old[4]:
                raise ValueError("Unchanged evidence sessions drifted")
        for task in ("search", "reading"):
            rows.append(
                relative(
                    arm,
                    task,
                    result[0][task],
                    s.checked(gain.BASE)[0][task],
                    reference[task],
                )
            )
    return [
        "Independent tools and reading. Restoring Matched reproduced all 240 sessions. Kept is limited to teacher successes.",
        "",
        *table("File/Task/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def report():
    if not gain.READY.is_file():
        return []
    doc = gain.checked()
    a, b = doc["rms"]
    ratio = doc["ratio"]
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-the-student-tell-when-a-change-should-matter). "
        f"Calibration only. The original root mean square signal was {a:.4f}. Reconstructing the edited rows gave {b:.4f}. The new output vector multiplies the original by {ratio:.3f}. Strong uses that vector alone. Rescaled combines it with Centered. The deployment size stays fixed.",
        "",
        '<a id="can-the-student-tell-when-a-change-should-matter"></a>',
        "",
        *reasoning(),
        *cross(),
        *tools(),
    ]
