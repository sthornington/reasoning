"""Compare changes to internal evidence selection with reloaded model outcomes."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_twin_trial as trial
import dense_three_wording_report as prior
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

transfer = prior.earlier.base
fit = trial.fit
TITLE = "**Can learning both records transfer the choice of evidence?**"
ANCHOR = "can-learning-both-records-transfer-the-choice-of-evidence"


def milestones():
    for cut in fit.CUTS:
        yield fit.marker(cut)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)


def screening(cut):
    doc = fit.checked(cut)
    files = trial.prior.source.fit.checked()["files"][cut]
    size = files["bytes"] + fit.head(cut, fit.BASE).stat().st_size
    rows = []
    for kind in ("total", *fit.data.panel.FAMILIES):
        for a in fit.ORDER[:-1]:
            rows.append(row(kind, a, *doc["held"][a][kind]))
    return [
        f"**{cut}** has {files['parameters']:,} model and adapter parameters. Total storage including the comparison is {size:,} bytes in each arm. The maximum discrepancy when reconstructing the old comparison is {doc['error']:.2e}. The largest change on protected command inputs is {max(d for _, d in doc['files'].values()):.2e}.",
        "",
        *table(
            "Task/Edit/Signs/Flip/Stable/Sets/All/Differ/Follow/Same/Preserve", rows, 2
        ),
    ]


def generated(p, cut):
    trial.verify(p, cut)
    z = trial.stage(p, cut)
    qs = prior.data.questions()[prior.data.section(p)]
    scores, runtime = {}, []
    for a in fit.ORDER[:-1]:
        raw, _h, sec, rss = z.checked(p, a)
        scores[a] = prior.measure(
            qs, transfer.prev.direct.score.bridge.decode(qs, raw)
        )[0]
        count = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
        runtime.append(
            row(
                p,
                a,
                *(f"{v:.2f}" for v in z.buffers(p, a)),
                f"{rss:.1f}",
                f"{1000 * sec / count:.2f}",
            )
        )
    return scores, runtime


def compare(p, models, target):
    rows = []
    for budget, ref in target.items():
        for unit in fit.UNITS:
            correct = ref[p][unit]
            base = models[fit.BASE][unit] & correct
            one = models[fit.factors.SINGLE][unit] & correct
            for a, score in models.items():
                hits = score[unit] & correct
                rows.append(
                    row(
                        budget,
                        unit,
                        a,
                        len(score[unit]),
                        len(correct),
                        len(hits),
                        len(correct - hits),
                        len(hits - base),
                        len(base - hits),
                        len(hits - one),
                        len(one - hits),
                    )
                )
    return [
        f"**Generated answers for {p}**",
        "",
        *table(
            "Budget/Unit/Edit/Right/Teacher/Kept/Missed/Gained/Lost/Over single/Under single",
            rows,
            3,
        ),
    ]


def report():
    done = [cut for cut in fit.CUTS if fit.marker(cut).exists()]
    if not done:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Each removed group contains {GROUP} channels. Start is the existing signed comparison. Single fits the longer-budget teacher’s vote on the requested record. Paired also fits what the teacher would say about the other record. Opposite changes that other record before asking about it. Direct uses brief teacher replies and Self uses the starting student. Only eight stored rows can change.",
        "",
        "**Diagnostic only.** On the earlier panel, fit each new edit without the scored scenarios. Supply the correct alphabet when converting the sign into a prediction. Signs counts 1,536 decisions, Flip and Stable each have 768 pairs, Sets requires all eight answers in each of 384 sets and All requires all three alphabets in 128 groups. Rows by task each have one quarter of those denominators.",
        "",
        "Switch the requested record while leaving both facts fixed. Differ and Same count pairs initially correct in both directions out of 384 pairs of each kind. Exchange only the middle two gate activations. Follow counts how many differing pairs then gave both exchanged answers. Preserve counts how many agreeing pairs stayed correct. These swaps take place in reconstructed comparisons.",
        "",
    ]
    target = None
    for cut in done:
        out.extend(screening(cut))
        scores, runtime = {}, []
        for p in trial.WORDS:
            if trial.marker(p, cut, trial.RESET).exists():
                scores[p], rows = generated(p, cut)
                runtime.extend(rows)
        if scores:
            if target is None:
                target = prior.teachers()
            out.extend(
                [
                    "Each generation used only the student. The original comparison and all responses matched on reopening and rollback. Gains and losses count teacher successes relative to Start and the last two columns compare against Single. Paired requires the same success under both wordings. These scenarios were excluded from fitting. Earlier baseline results influenced the design.",
                    "",
                ]
            )
            if len(scores) == 2:
                x, y = (scores[p] for p in trial.WORDS)
                scores[prior.JOINT] = {a: prior.joint(x[a], y[a]) for a in x}
                out.extend(
                    table(
                        "Task/Edit/Joint answers/Joint sets/Joint all",
                        [
                            row(
                                k,
                                a,
                                *(
                                    sum(key[0] == k for key in s[u])
                                    for u in ("answer", "both", "all")
                                ),
                            )
                            for k in fit.data.panel.FAMILIES
                            for a, s in scores[prior.JOINT].items()
                        ],
                        2,
                    )
                )
            for p, models in scores.items():
                out.extend(compare(p, models, target))
            out.extend(
                [
                    "Memory in MiB. Milliseconds per input include repeats and tracing.",
                    "",
                    *table("Panel/Edit/KV/Device/Buffers/RSS/ms", runtime, 2),
                ]
            )
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, trial.RESET).exists():
                trial.verify(p, cut)
                z = isolated(transfer)
                z.trial = trial.engine(cut)
                z.fit = z.trial.fit
                out.extend(z.tools() if p == trial.TOOLS else z.logic(p))
    return out
