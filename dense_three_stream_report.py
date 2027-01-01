"""Real GGUF sizes, independent answers and disagreement with the diagnostic masks."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_narrow_report as previous
import dense_three_stream_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit, pilot = trial.fit, trial.pilot
TITLE = "**How much of the original model survived the larger physical cuts?**"
ANCHOR = "how-much-of-the-original-model-survived-the-larger-physical-cuts"


def milestones():
    yield fit.READY
    yield pilot.READY
    for p in trial.PANELS:
        yield trial.marker(p, fit.RESET)


def sizes(doc):
    rows = []
    for a in fit.ORDER[:-1]:
        d = doc["files"][a]
        size = d["bytes"] + fit.head(a).stat().st_size
        saved = doc["files"][fit.BASE]["bytes"] - d["bytes"]
        rows.append(
            row(
                a,
                len(doc["selected"].get(a, [])),
                d["parameters"],
                d["bytes"],
                fit.head(a).stat().st_size,
                size,
                saved,
                f"{saved / (saved + size):.2%}",
            )
        )
    return [
        f"Each removed group contains {GROUP} channels. Each export was rebuilt in temporary storage, reopened and verified against its checksums. Each deployment needs one GGUF model, its own adapter and the unchanged output file. Parameters cover the model and adapter. Total counts all three files.",
        "",
        *table(
            "File/Groups/Parameters/Model plus adapter/Output/Total/Saved/Reduction",
            rows,
            1,
        ),
    ]


def overlap():
    p = trial.CROSS
    if not trial.marker(p, fit.RESET).exists():
        return []
    mask = trial.masks.experiment().stage(p)
    model = trial.experiment().stage(p)
    mask.checked(p, fit.RESET)
    model.checked(p, fit.RESET)
    data = pilot.data
    qs = data.questions()
    gold = data.reference().checked()["rows"]
    teacher = [
        [q.uid, text, n, done, None]
        for q, (_, text, n, done) in zip(qs, gold, strict=True)
    ]
    metrics = previous.earlier.earlier.cross
    target = metrics.measure(qs, teacher)[0]
    rows, comparison, items = [], [], {}
    for a in fit.ORDER[:-1]:
        reply, h, *_ = model.checked(p, a)
        proxy, v, *_ = mask.checked(p, a)
        output = previous.earlier.prev.direct.score.bridge.decode(qs, reply)
        diag = previous.earlier.prev.direct.score.bridge.decode(qs, proxy)
        if a == fit.BASE and (reply != proxy or h != v):
            raise ValueError("Different unchanged comparison")
        scores = metrics.measure(qs, output)[0]
        items[a] = scores
        predicted = metrics.measure(qs, diag)[0]["answer"]
        t = target["answer"]
        rows.append(
            row(
                a,
                *previous.earlier.earlier.agreement(reply, h, proxy, v),
                len((scores["answer"] - predicted) & t),
                len((predicted - scores["answer"]) & t),
            )
        )
    for n in fit.rank.BUDGETS:
        for unit in ("answer", "both", "all"):
            t = target[unit]
            x, y = [
                items[k + str(n)][unit] & t for k in (fit.rank.PAIRED, fit.rank.CONTROL)
            ]
            comparison.append(
                row(
                    n,
                    unit,
                    len(t),
                    len(x & y),
                    len(x - y),
                    len(y - x),
                    len(t - (x | y)),
                )
            )
    return [
        "The diagnostic mask and the physical export use the same groups. Error compares comparison signals relative to the masked signal norm. Sign and Same are matching signs and exact replies. The last two columns compare teacher successes.",
        "",
        *table("File/Error/Sign/Same/Physical only/Mask only", rows, 1),
        "Compare each physical edit with a random edit of the same size in every layer on the teacher’s successful examples.",
        "",
        *table(
            "Groups/Unit/Teacher/Both students/Paired only/Random only/Neither",
            comparison,
            2,
        ),
    ]


def report():
    if not fit.READY.exists():
        return []
    width = isolated(previous)
    width.fit, width.trial, width.pilot = fit, trial, pilot
    scores = isolated(previous.earlier)
    scores.fit, scores.trial = fit, trial
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *sizes(fit.checked()),
        *width.cpu(),
        *scores.logic(trial.CROSS),
        *overlap(),
        *scores.logic(trial.REPLAY),
        *scores.tools(),
    ]
