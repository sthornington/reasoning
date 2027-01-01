"""Report single-prompt generalization of learned gate and value alignment."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_detour_report as graph
import dense_three_rephrase_trial as test
import dense_three_tangent_report as old
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

trial, fit = test.trial, test.fit
words = old.paired.prior
bridge = old.paired.transfer.prev.direct.score.bridge
TITLE = "**Can one file learn to make the same decision in two wordings?**"
ANCHOR = "can-one-file-learn-to-make-the-same-decision-in-two-wordings"


def milestones():
    for cut in fit.CUTS:
        yield fit.marker(cut)
        yield trial.marker(test.words[1], cut, fit.BASE)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)
        for p in test.other.data.PANELS:
            yield test.other.marker(p, cut, trial.RESET)


def training(cut):
    doc = fit.checked(cut)
    ref = trial.prior.source.fit.checked()["files"][cut]
    size = ref["bytes"] + fit.head(cut, fit.BASE).stat().st_size
    rows = [
        row(view, a, *doc["held"][a][view])
        for view in fit.VIEWS
        for a in fit.ORDER[:-1]
    ]
    return [
        f"**{cut}** has {ref['parameters']:,} model and adapter parameters. All versions use {size:,} bytes including the comparison. Maximum change on protected commands is {max(v[1] for v in doc['files'].values()):.2e}. Reproducing the single-description fit gave a maximum discrepancy of {doc['error']:.2e}.",
        "",
        *table("Calibration/Edit/Signs/Flip/Stable/Sets/All", rows, 2),
    ]


def combine(scores, panels):
    x, y = (scores[p] for p in panels)
    if x.keys() != y.keys():
        raise ValueError("Unmatched descriptions")
    return {a: words.joint(x[a], y[a]) for a in x}


def pilot(cut):
    """Require the original repair to reproduce after independent Joint generation."""
    scores = {}
    for p in test.words:
        z, prev = trial.stage(p, cut), test.prior.stage(p, cut)
        start = z.checked(p, fit.BASE)
        if (
            start[:2] != prev.checked(p, fit.BASE)[:2]
            or start[:2] != prev.checked(p, fit.RESET)[:2]
        ):
            raise ValueError("Starting controls changed after paired edit")
        qs = words.data.questions()[words.data.section(p)]
        scores[p] = {
            a: words.measure(qs, bridge.decode(qs, raw))[0]
            for a, (raw, *_) in (
                (fit.BASE, start),
                (fit.ORIGINAL, prev.checked(p, fit.ORIGINAL)),
                (test.JOINT, z.checked(p, test.JOINT)),
            )
        }
    scores[words.JOINT] = combine(scores, test.words)
    return scores


def conservation(cut, refs):
    """Separate gains from lost decisions previously shared by the intact student and teacher."""
    records = {}
    for p in test.words:
        earlier = words.trial.stage(p)
        raw = earlier.checked(p, words.trial.BASE)
        if raw[:2] != earlier.checked(p, words.trial.RESET)[:2]:
            raise ValueError("Wider student did not reproduce")
        qs = words.data.questions()[words.data.section(p)]
        stage = trial.stage(p, cut)
        runs = {trial.BASE: raw, **{a: stage.checked(p, a) for a in fit.ORDER[:-1]}}
        records[p] = {
            a: words.measure(qs, bridge.decode(qs, data[0]))[0]
            for a, data in runs.items()
        }
    paired = combine(records, test.words)
    rows = []
    for budget, target in refs.items():
        for k in ("total", *fit.data.panel.FAMILIES):
            for unit in ("answer", "both", "all"):
                right = {
                    x for x in target[words.JOINT][unit] if k == "total" or x[0] == k
                }
                base = paired[trial.BASE][unit] & right
                for a in fit.ORDER[:-1]:
                    hits = paired[a][unit] & right
                    rows.append(
                        row(
                            budget,
                            k,
                            unit,
                            a,
                            len(right),
                            len(base),
                            len(hits),
                            len(base & hits),
                            len(hits - base),
                            len(base - hits),
                            len(right - hits),
                        )
                    )
    return [
        "**Conservation relative to the wider student.** Require the same teacher success under both descriptions. Wider counts successes also solved by the intact 589.68 MB student. Edited counts those solved by this version. Common counts the overlap. Gained and Lost use Wider as the reference. Missed counts all teacher successes absent from Edited.",
        "",
        *table(
            "Budget/Task/Unit/Edit/Teacher/Wider/Edited/Common/Gained/Lost/Missed",
            rows,
            4,
        ),
    ]


def generation(cut, refs):
    stage = isolated(old)
    stage.fit, stage.trial = fit, trial
    if all(trial.marker(p, cut, fit.RESET).exists() for p in test.words):
        for p in test.words:
            test.verify(p, cut)
        return [*stage.generation(cut, refs), *conservation(cut, refs)]
    scores = pilot(cut)
    out = [
        "**Early generation check.** After Joint, reopening Start reproduced the earlier text and comparisons under both wordings. Shared uses the previous verified run. The remaining controls and final rollback are pending. Gained and Lost measure changes on teacher successes relative to Start.",
        "",
        *stage.families(scores[words.JOINT], refs),
    ]
    for p, hits in scores.items():
        out.extend(stage.compare(p, hits, refs))
    return out


def graphs(cut, refs):
    panels, arms = graph.data.PANELS, test.other.ORDER[:-1]
    scores, rows, counts, cost = {}, [], [], []
    for p in panels:
        test.verify(p, cut)
        z = test.other.stage(p, cut)
        qs = graph.data.questions()[graph.data.section(p)]
        scores[p] = {}
        for a in arms:
            raw, _, sec, rss = z.checked(p, a)
            scores[p][a] = graph.cross.measure(qs, bridge.decode(qs, raw))[0]
            ref = z.fit.deployment(a)[1]
            count = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
            cost.append(
                row(
                    p,
                    a,
                    ref["parameters"],
                    ref["bytes"] + z.fit.head(a).stat().st_size,
                    *(f"{x:.2f}" for x in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * sec / count:.2f}",
                )
            )
    scores[graph.BOTH] = combine(scores, panels)
    for p, cases in scores.items():
        rows.extend(graph.per_task(p, cases, graph.data.KINDS, arms))
        counts.extend(graph.overlap(p, cases, refs))
    return [
        "**New connection problems.** Interior changes the middle of a path while holding endpoint edges and vertex degrees fixed. Each task has 384 questions, 192 pairs per contrast, 96 sets and 32 groups. Changes use Start as reference with 95% intervals from resampling eight scenarios per task. The two controls and rollback reproduced.",
        "",
        *table("Panel/Task/Edit/Right/Flip/Stable/Sets/All/Change/Low/High", rows, 3),
        *table(
            "Panel/Budget/Task/Unit/Edit/Teacher/Kept/Missed/Gained/Lost", counts, 5
        ),
        "Bytes include the comparison. Memory in MiB. Milliseconds per input include tracing and repeats.",
        "",
        *table("Panel/Edit/Parameters/Bytes/KV/Device/Buffers/RSS/ms", cost, 2),
    ]


def report():
    done = [c for c in fit.CUTS if fit.marker(c).exists()]
    if not done:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Both students were trimmed in groups of {GROUP} channels. Start uses the earlier repair. Shared uses the teacher to adjust four values together. Joint then learns to reproduce four gates and four values across two descriptions. Match-gates and Match-values take the corresponding half of Joint. Shuffled breaks the pairings while matching the size of the weight change. Two-signals fits the same teacher vote to both descriptions. Hybrid aligns gates before fitting those votes.",
        "",
        "**Internal check.** Hold out whole scenarios in four folds. Supply the correct output code when reading the sign. In each view there are 1,536 decisions, 768 pairs requiring a flip, 768 requiring stability, 384 sets requiring all eight decisions and 128 groups requiring all three codes. Paired counts the intersection of the two views.",
        "",
        "**Independent generation.** Each evaluation prompt is used alone. Replica and Reword use different scenarios from training but reuse the wording patterns. These panels informed the design, so this measures a repair on known formats. The connection test separately checks new graph structures.",
        "",
    ]
    refs = graph_refs = None
    for cut in done:
        out.extend(training(cut))
        if trial.marker(test.words[1], cut, fit.BASE).exists():
            if refs is None:
                refs = words.teachers()
            out.extend(generation(cut, refs))
        if all(
            test.other.marker(p, cut, fit.RESET).exists() for p in graph.data.PANELS
        ):
            if graph_refs is None:
                graph_refs = graph.teachers()
            out.extend(graphs(cut, graph_refs))
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, fit.RESET).exists():
                test.verify(p, cut)
                z = isolated(old.paired.transfer)
                z.trial = trial.engine(cut)
                z.fit = z.trial.fit
                out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out
