"""Keep partial activation recovery separate from retained teacher successes."""

import dense_three_absorb_trial as study
import dense_three_gate_report as gate
import dense_three_select_report as prior
from dense_channel_report import table
from dense_switch_fit import response
from followups import row

export, fit = study.export, study.fit
paired = prior.paired
WORDS, JOINT = study.PANELS, paired.words.JOINT
TITLE = "**Can nearby channel groups compensate for a deeper physical cut?**"
ANCHOR = "can-nearby-channel-groups-compensate-for-a-deeper-physical-cut"


def milestones():
    yield fit.READY
    yield export.READY
    for p in WORDS:
        yield study.marker(p, study.RESET)


def compare(rows, panel, task, unit, before, after, scores, ref):
    m = prior.matched(scores[before][unit], scores[after][unit], ref[panel][unit], task)
    rows.append(row(panel, task, unit, before, after, *m))


def comparison_table(rows):
    return table(
        "Panel/Task/Unit/From/To/Right/Teacher/Before/After/Missed/Gained/Lost/Net/Low/High/Up/Down",
        rows,
        5,
    )


def assess(qs, raw, trace):
    records = paired.bridge.decode(qs, raw)
    indices = paired.words.data.prior.pairs(qs)
    invalid = {k for k, i in indices.items() if not response(qs[i], records[i][1])}
    signs = gate.signs(qs, trace)
    correct = {k for k, i in indices.items() if signs[i] == qs[i].answer}
    hits = paired.words.measure(qs, records)[0]
    hits.update(invalid=invalid, sign=correct)
    return hits


def lost_stage(before, after, ref):
    """Partition lost teacher successes by sign first, then by reply validity."""
    lost = (before["answer"] & ref["answer"]) - after["answer"]
    late = lost & after["sign"]
    return (
        len(lost),
        len(lost - late),
        len(late & after["invalid"]),
        len(late - after["invalid"]),
    )


def common(scores, ref, previous, new):
    """Hold the teacher set fixed across wordings. Partition all losses, including both."""
    a, b = (scores[p][previous]["answer"] for p in WORDS)
    x, y = (scores[p][new]["answer"] for p in WORDS)
    keep = ref[JOINT]["answer"] & a & b
    result = [
        len(keep & x & y),
        len((keep & x) - y),
        len((keep & y) - x),
        len(keep - (x | y)),
    ]
    if sum(result) != len(keep):
        raise ValueError("Unaccounted joint loss")
    return row(previous, new, len(keep), *result)


def generations(panels):
    refs = paired.words.teachers()
    targets = refs["direct"]
    scores, runtime = {}, []
    cuts = fit.selector.CUTS
    for p in WORDS:
        qs = paired.words.data.questions()[paired.words.data.section(p)]
        runs = scores[p] = {}
        for c in cuts:
            raw, traces, *_ = study.original.stage(p, c).checked(p, fit.selector.ONLY)
            runs[c] = assess(qs, raw, traces)
        if p not in panels:
            continue
        study.verify(p)
        z = study.study().stage(p)
        for a in study.ORDER[:-1]:
            raw, traces, sec, rss = z.checked(p, a)
            runs[a] = assess(qs, raw, traces)
            n = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
            runtime.append(
                row(
                    p,
                    a,
                    len(runs[a]["invalid"]),
                    *(f"{v:.2f}" for v in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * sec / n:.2f}",
                )
            )
        if runs[study.BASE] != runs[fit.ORIGIN]:
            raise ValueError("Scores changed on baseline replay")
    x, y = (scores[p] for p in WORDS)
    scores[JOINT] = {a: paired.words.joint(x[a], y[a]) for a in x if a in y}
    rows, losses, budgets, diagnostic = [], [], [], []
    for p, runs in scores.items():
        pairs = [cuts]
        if study.BASE in runs:
            pairs.extend((study.BASE, a) for a in export.EDITS)
            for n in fit.BUDGETS:
                pairs.extend(
                    (k + str(n), fit.LEARNED + str(n)) for k in fit.METHODS[:-1]
                )
        for u, v in pairs:
            if p == JOINT:
                losses.append(common(scores, targets, u, v))
            else:
                diagnostic.append(
                    row(p, u, v, *lost_stage(runs[u], runs[v], targets[p]))
                )
            for unit in paired.words.UNITS:
                tasks = (
                    fit.selector.TASKS
                    if p == JOINT and unit in ("answer", "both")
                    else ("total",)
                )
                for k in tasks:
                    compare(rows, p, k, unit, u, v, runs, targets)
            if "long" in refs:
                for unit in ("answer", "both", "all"):
                    compare(budgets, p, "total", unit, u, v, runs, refs["long"])
    return [
        "Spared26 and Spared53 each have a separately fitted five-row comparison. Reference uses the latter, including exactly the same comparison bytes as every deeper cut. Replica and Reword use the same decisions under two different descriptions. Paired requires success under both. The design used earlier results on these scenarios.",
        "",
        "Right counts all correct outcomes of the second student. Before and After count successes shared with the direct 120B teacher. Each panel includes 1,536 answers. Both requires all eight correct in a matched set. All further requires three response codes. Low and High give exploratory 95% intervals on the net change from 4,000 resamples of scenarios within tasks.",
        "",
        *comparison_table(rows),
        "Restrict to decisions both the teacher and the first student answered correctly in both phrasings. The last four columns partition them by the second student's success.",
        "",
        *table("From/To/Reference/Both/Replica only/Reword only/Neither", losses, 2),
        "On each wording, partition lost teacher successes by the comparison sign recorded in the second student. Sign counts incorrect or zero signals. When the signal is correct given the required alphabet, split misses into invalid replies and valid wrong answers. This locates a discrepancy and cannot establish that replacing the sign would fix it.",
        "",
        *table(
            "Panel/From/To/Lost/Sign/Invalid with correct sign/Wrong with correct sign",
            diagnostic,
            3,
        ),
        *(
            ["With the longer teacher budget", "", *comparison_table(budgets)]
            if budgets
            else []
        ),
        *(
            [
                "Independent replies after successful rollback. Invalid includes unfinished or unrecognized answers. Memory is in MiB. Milliseconds per input include trace collection and repeats.",
                "",
                *table("Panel/Edit/Invalid/KV/Device/Buffers/RSS/ms", runtime, 2),
            ]
            if runtime
            else [
                "The deeper cuts are awaiting independent generation and rollback.",
                "",
            ]
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    doc = fit.checked()
    rows, layouts = [], []
    for a, (_, v, _, errors) in doc.items():
        gains = [x for values in v for x in values if x]
        rows.append(
            row(
                a,
                len(gains),
                f"{min(gains):.4f}",
                f"{max(gains):.4f}",
                *(f"{x:.3%}" for x in errors),
            )
        )
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Start with the 540 MB student. Remove another 27 or 53 groups of 256 channels after estimating how much of their contribution the survivors can recover. Plain uses unchanged scales, Mean gives each layer its mean fitted gain, Rotate redistributes the same gains within each layer, and Fitted applies the learned gains in place. The errors below are relative to the surviving sum on archived inputs from the wider student. They are estimates before rerunning the reduced model.",
        "",
        *table(
            "Cut/Groups/Min/Max/Final/Change/Command final/Past/Command past/Worst",
            rows,
            1,
        ),
    ]
    if not export.READY.exists():
        return out
    files = export.checked()["files"]
    for a in study.ORDER[:-1]:
        info = files[a]
        size = export.head(a).stat().st_size
        layouts.append(
            row(a, info["parameters"], info["bytes"], size, info["bytes"] + size)
        )
    out.extend(
        [
            "The parameter count includes model and adapter. Total includes the frozen comparison file and excludes the runtime.",
            "",
            *table(
                "File/Parameters/Body bytes/Comparison bytes/Total bytes", layouts, 1
            ),
        ]
    )
    if all(
        study.original.trial.marker(p, c, study.RESET).exists()
        for p in WORDS
        for c in fit.selector.CUTS
    ):
        out.extend(
            generations([p for p in WORDS if study.marker(p, study.RESET).exists()])
        )
    return out
