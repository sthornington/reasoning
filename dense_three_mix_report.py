"""Report the multiplication check and the fixed-budget phrasing experiment."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_mix_study as study
import dense_three_mix_trial as test
import dense_three_rephrase_report as paired
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit, trial, exam = test.fit, test.trial, test.exam
fresh = test.fresh
prior = paired.words
TITLE = "**Does the repair work when the evidence and question change separately?**"
ANCHOR = "does-the-repair-work-when-the-evidence-and-question-change-separately"


def milestones():
    yield exam.READY
    yield exam.DEST
    for cut in fit.CUTS:
        yield study.marker(cut)
        yield paired.trial.marker(paired.test.words[1], cut, study.VALUE)
        for p in exam.PANELS:
            yield fresh.marker(p, cut, trial.RESET)
        for p in (trial.TOOLS, trial.REPLAY):
            yield trial.marker(p, cut, trial.RESET)


def diagnostics(cut):
    doc = study.checked(cut)
    model = fit.checked(cut)
    ref = trial.prior.source.fit.checked()["files"][cut]
    size = ref["bytes"] + fit.head(cut, fit.FULL).stat().st_size
    variants = doc["counts"]
    rows = [
        row(name, a, *v[name])
        for name in (*study.GROUPS, *(p + "-" + k for p, k in study.GROUPS["every"]))
        for a, v in variants.items()
    ]
    return [
        f"**{cut}** has {ref['parameters']:,} model and adapter parameters and uses {size:,} bytes with the comparison. The new solver reproduced the earlier Joint weights to within {model['error']:.2e}. Maximum command drift was {max(v[2] for v in model['files'].values()):.2e}. The largest error in the interaction identity was {doc['error']:.2e}.",
        "",
        *table("Phrasing/Edit/Signs/Flip/Stable/Sets/All", rows, 2),
    ]


def halves(cut):
    """Check the two measured halves before the final rollback for the longer series."""
    seq = paired.test.words
    if not paired.trial.marker(seq[1], cut, study.VALUE).exists():
        return []
    scores = {}
    arms = (study.SHARED, study.GATE, study.VALUE, fit.JOINT)
    for p in seq:
        z, old = paired.trial.stage(p, cut), paired.test.prior.stage(p, cut)
        qs = prior.data.questions()[prior.data.section(p)]
        for a in (fit.BASE, study.SHARED):
            if z.checked(p, a)[:2] != old.checked(p, a)[:2]:
                raise ValueError("Reopened earlier control changed")
        scores[p] = {
            a: prior.measure(qs, paired.bridge.decode(qs, z.checked(p, a)[0]))[0]
            for a in arms
        }
    both = paired.combine(scores, seq)
    t = prior.teachers()["direct"][prior.JOINT]
    rows = []
    for a in arms:
        for k in ("answer", "both", "all"):
            teacher = t[k]
            hits = both[a][k] & teacher
            ref = both[study.SHARED][k] & teacher
            rows.append(
                row(
                    a,
                    k,
                    *(len(scores[p][a][k]) for p in seq),
                    len(both[a][k]),
                    len(teacher),
                    len(hits),
                    len(teacher - hits),
                    len(hits - ref),
                    len(ref - hits),
                )
            )
    complete = all(paired.trial.marker(p, cut, fit.RESET).exists() for p in seq)
    if complete:
        for p in seq:
            paired.test.verify(p, cut)
    status = (
        "The final rollback also matched."
        if complete
        else "The final rollback of the full series is pending."
    )
    return [
        "**Actual generation on the earlier two descriptions.** Start and Shared reproduced their earlier responses and comparison traces. "
        + status
        + " These rows cover all four tasks. Teacher successes are exact intersections under both descriptions with the 24-token limit. Changes use Shared as reference.",
        "",
        *table("Edit/Unit/First/Second/Both/Teacher/Kept/Missed/Gained/Lost", rows, 2),
    ]


def teachers():
    qs = exam.questions()
    records = exam.reference().checked()["rows"]
    answers = [
        [q.uid, s.strip() if done else "", n, done, None]
        for q, (_, s, n, done) in zip(qs, records, strict=True)
    ]
    scores = {
        p: prior.measure(qs[exam.section(p)], answers[exam.section(p)])[0]
        for p in exam.PANELS
    }
    scores[prior.JOINT] = prior.joint(*scores.values())
    return {"direct": scores}


def generated(cut, refs):
    scores, cost = {}, []
    for p in exam.PANELS:
        if not fresh.marker(p, cut, trial.RESET).exists():
            continue
        fresh.verify(p, cut)
        z = fresh.stage(p, cut)
        qs = exam.questions()[exam.section(p)]
        scores[p] = {}
        for a in fresh.ORDER[:-1]:
            raw, _, sec, rss = z.checked(p, a)
            scores[p][a] = prior.measure(qs, paired.bridge.decode(qs, raw))[0]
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
    if not scores:
        return []
    out = [
        "**Fresh generation.** Original is the wider student. Start is the trimmed student with its first repair. Gains and losses count teacher successes relative to Start. Reopening Original restored its answers and comparison traces.",
        "",
    ]
    if len(scores) == 2:
        scores[prior.JOINT] = paired.combine(scores, exam.PANELS)
        out.extend(paired.old.families(scores[prior.JOINT], refs))
    for p, models in scores.items():
        out.extend(paired.old.compare(p, models, refs))
    return [
        *out,
        "Memory in MiB. Milliseconds per prompt include repeats and tracing.",
        "",
        *table("Panel/Edit/Parameters/Bytes/KV/Device/Buffers/RSS/ms", cost, 2),
    ]


def report():
    done = [c for c in fit.CUTS if study.marker(c).exists()]
    if not done:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Each physical cut removes groups of {GROUP} channels. Joint saw two descriptions of every calibration question. Rotate uses the same number of prompts, varying which part changes in the second description. Four learns from all four combinations. Scramble uses all four but shuffles the target histories within task, rule and code and matches the weight change in Four.",
        "",
        "The comparison multiplies each activated gate by a value. Additive removes only the product of their two changes from Joint. It is an internal diagnostic. Match-gates and Match-values use the corresponding rows in the actual files. Shared precedes these changes.",
        "",
        "**Internal signs on eight earlier route scenarios.** Original requires success on both previous phrasings, Mixed on both recombinations, Order on four versions with the endpoints in reverse order and Every on all eight descriptions. Counts use 384 decisions, 192 pairs of each kind, 96 complete sets and 32 groups covering all answer codes. The correct answer alphabet is supplied.",
        "",
        "**Independent generation on new scenarios.** Composed combines familiar facts and questions. Novel uses different language for all four tasks. Each panel contains 1,536 questions, 768 pairs of each kind, 384 sets and 128 groups. Paired requires success on the same cases in both panels. These route problems still permit an endpoint shortcut. The separate connection test changes middle links.",
        "",
    ]
    refs = teachers() if exam.DEST.exists() else None
    if refs:
        out.extend(
            table(
                "Teacher/Right/Flip/Stable/Sets/All",
                [
                    row(p, *(len(v[k]) for k in fit.UNITS))
                    for p, v in refs["direct"].items()
                ],
                1,
            )
        )
    for cut in done:
        out.extend(diagnostics(cut))
        out.extend(halves(cut))
        if refs:
            out.extend(generated(cut, refs))
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, trial.RESET).exists():
                trial.verify(p, cut)
                z = isolated(paired.old.paired.transfer)
                z.trial = trial.engine(cut)
                z.fit = z.trial.fit
                out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out
