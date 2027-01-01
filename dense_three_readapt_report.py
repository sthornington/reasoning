"""Track internal comparisons, generated decisions, and conservation separately."""

import dense_three_absorb_report as earlier
import dense_three_readapt_trial as study
from dense_channel_report import table
from followups import row

fit = study.fit
cap = fit.cap
paired = earlier.paired
TITLE = "**Can new projections recover the decision after pruning?**"
ANCHOR = "can-new-projections-recover-the-decision-after-pruning"
WIDE = "540 MB"
PAIRS = (
    (fit.BASE, fit.TEACHER),
    (fit.BASE, fit.TRANSPORT),
    (fit.SWAP, fit.TRANSPORT),
    (fit.TEACHER, fit.TRANSPORT),
    (WIDE, fit.TEACHER),
    (WIDE, fit.TRANSPORT),
)


def milestones():
    for c in cap.CUTS:
        yield fit.marker(c)
        for p in study.PANELS:
            yield study.marker(c, p)


def diagnostic(c):
    doc = fit.checked(c)
    files = cap.export.checked()["files"][c]
    target = fit.ORIGINAL.stat().st_size
    drift = max(t[1] for t in doc["heads"].values())
    return [
        f"**{c}** has {files['parameters']:,} body and adapter parameters. Its {target:,}-byte comparison brings total size to {files['bytes'] + target:,} bytes. Only the final 14,080 coefficients change. The maximum absolute response of a new projection on the 96 command inputs was {drift:.2e}. This checks those inputs only.",
        "",
        *table(
            "Comparison/Sign/Flip/Stable/Complete/All codes",
            [row(a, *doc["held"][a]) for a in fit.ORDER[:-1]],
            1,
        ),
    ]


def output_errors(qs, raw, signs):
    """Audit the alphabet only after a correct sign. Do not rescore answers."""
    changed = same = stopped = other = 0
    for q, (ids, text), sign in zip(qs, raw, signs, strict=True):
        if sign != q.answer:
            continue
        token = text.strip().upper() if ids[-1] == 2 else ""
        opposite = ("A", "B") if q.code == "word" else ("YES", "NO")
        if token in opposite:
            changed += 1
            same += (token in ("YES", "A")) == (sign in ("YES", "A"))
        elif len(ids) == 1 and ids[-1] == 2:
            stopped += 1
        elif token != q.answer:
            other += 1
    return changed, same, stopped, other


def fetch(c, p):
    study.verify(c, p)
    z = study.stage(c, p)
    qs = paired.words.data.questions()[paired.words.data.section(p)]
    ref = cap.physical.original.stage(p, fit.ORIGIN)
    runs = {WIDE: earlier.assess(qs, *ref.checked(p, fit.old.ONLY)[:2])}
    runtime, errors = [], []
    for a in fit.ORDER[:-1]:
        raw, signals, sec, rss = z.checked(p, a)
        runs[a] = earlier.assess(qs, raw, signals)
        errors.append(
            row(p, a, *output_errors(qs, raw, earlier.gate.signs(qs, signals)))
        )
        n = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
        runtime.append(
            row(
                p,
                a,
                *(f"{v:.2f}" for v in z.buffers(p, a)),
                f"{rss:.1f}",
                f"{1000 * sec / n:.2f}",
            )
        )
    return runs, runtime, errors


def breakdown(hits, target):
    """Classify each missed teacher success once. The sign assumes a known alphabet."""
    missing = target - hits["answer"]
    good = missing & hits["sign"]
    return [
        len(target & hits["answer"]),
        len(missing - good),
        len(good & hits["invalid"]),
        len(good - hits["invalid"]),
    ]


def generated(c, panels):
    refs = paired.words.teachers()
    scores, runtime, diagnosis, errors = {}, {}, [], []
    for p in panels:
        scores[p], runtime[p], audit = fetch(c, p)
        errors.extend(audit)
        for a, hits in scores[p].items():
            diagnosis.append(
                row(
                    p,
                    a,
                    len(hits["sign"]),
                    len(hits["invalid"]),
                    len(hits["answer"]),
                    *breakdown(hits, refs["direct"][p]["answer"]),
                )
            )
    if len(panels) == 2:
        scores[earlier.JOINT] = paired.combine(scores, panels)
    out = [
        "Generated replies on problems separate from fitting. The scenarios informed earlier designs. Sign supplies the required alphabet for an internal diagnostic. Invalid includes unfinished or unrecognized replies. Right counts all correct replies. The last four columns partition direct teacher successes into shared replies, misses with a wrong or zero comparison, invalid output despite the right sign and a valid wrong answer despite the right sign.",
        "",
        *table(
            "Panel/Reader/Sign/Invalid/Right/Shared/Sign miss/Invalid after sign/Wrong after sign",
            diagnosis,
            2,
        ),
        "Among correct internal signs on all prompts, count replies using the other alphabet, immediate stops and remaining mismatches. Same sign is a subset of Other alphabet that used YES or A for positive and NO or B for negative. This diagnostic ignores case and surrounding whitespace, requires termination and gives no answer credit.",
        "",
        *table("Panel/Reader/Other alphabet/Same sign/Stop/Other mismatch", errors, 2),
        "Flip requires both answers when relevant evidence changes, Stable requires both when the other record changes, Both requires all eight replies and All spans three response codes. Paired requires success on both phrasings. Sets overlap. Before and After count teacher successes retained by the two indicated files. Low and High are exploratory 95% intervals for the net change from 4,000 resamples of scenarios within tasks.",
        "",
    ]
    for budget, t in refs.items():
        rows = []
        for p, models in scores.items():
            for u, v in PAIRS:
                for unit in fit.old.UNITS:
                    tasks = (
                        fit.old.TASKS
                        if p == earlier.JOINT and unit in ("answer", "both")
                        else ("total",)
                    )
                    for task in tasks:
                        earlier.compare(rows, p, task, unit, u, v, models, t)
        out.extend([f"Teacher budget {budget}", "", *earlier.comparison_table(rows)])
    if len(panels) == 2:
        out.extend(
            [
                "Among the 540 MB model’s shared successes on both descriptions, where did each cut fail?",
                "",
                *table(
                    "From/To/Reference/Both/Familiar only/Reword only/Neither",
                    [
                        earlier.common(scores, refs["direct"], WIDE, a)
                        for a in fit.ORDER[:-1]
                    ],
                    2,
                ),
            ]
        )
    return out + [
        "The frozen comparison reproduced its replies and traces after rollback. Runtime memory is in MiB. Milliseconds per input include repeats and traces.",
        "",
        *table(
            "Panel/Reader/KV/Device/Buffers/RSS/ms",
            [v for items in runtime.values() for v in items],
            2,
        ),
    ]


def report():
    cuts = [c for c in cap.CUTS if fit.marker(c).exists()]
    if not cuts:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Frozen retains the 540 MB projections. Teacher fits the same five targets from the longer 120B votes on the new activations. Aligned copies the five continuous responses from the 540 MB file. Exchanged copies its responses to the other request on the same evidence. Each file uses one prompt at inference. No donor or task label is provided.",
        "",
        "The first table per size measures signs on four training descriptions with the answer alphabet supplied. Each new fit withholds whole scenarios in four folds. The 540 MB source previously saw all these scenarios, so its projections and the targets derived from them have an advantage. The independent generations below provide the comparison that matters for retention.",
        "",
    ]
    for c in cuts:
        out.extend(diagnostic(c))
        panels = [p for p in study.PANELS if study.marker(c, p).exists()]
        if panels:
            out.extend(generated(c, panels))
        else:
            out.extend(["Independent generation and rollback are pending.", ""])
    return out
