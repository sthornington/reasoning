"""Compare a diagnostic sign with actual answers, then measure independent delivery edits."""

from collections import Counter

import dense_three_gate_report as gate
import dense_three_plane_trial as trial
import dense_three_sketch_report as base
from dense_action_parent import isolated
from dense_channel_report import table
from dense_switch_fit import response
from followups import row

fit = trial.fitted
TITLE = "**Can a final residual edit preserve how the answer is expressed?**"
ANCHOR = "can-a-final-residual-edit-preserve-how-the-answer-is-expressed"


def milestones():
    for cut in fit.CUTS:
        yield trial.prior.marker(trial.CROSS, cut, trial.RESET)
        yield fit.marker(cut)
        for p in trial.PANELS:
            yield trial.marker(p, cut, trial.RESET)


def reason(q, record, tokens):
    _, text, _, done, _ = record
    if tokens[0] == 2:
        return "stop"
    if not done:
        return "unfinished"
    if not text.strip():
        return "blank"
    if response(q, text):
        return "wrong"
    if text.strip().upper() in ("A", "B", "YES", "NO"):
        return "format"
    return "other"


def diagnostic(qs, index, raw, h):
    decoded = base.prev.direct.score.bridge.decode(qs, raw)
    signed = [
        [q.uid, s, 1, True, None] for q, s in zip(qs, gate.signs(qs, h), strict=True)
    ]
    actual, estimated = [
        base.earlier.cross.measure(qs, x)[0] for x in (decoded, signed)
    ]
    before, after = estimated["answer"], actual["answer"]
    categories = Counter(
        reason(qs[i], decoded[i], raw[i][0])
        for k in before - after
        for i in (index[k],)
    )
    keys = ("wrong", "format", "blank", "stop", "unfinished", "other")
    if sum(categories[k] for k in keys) != len(before - after):
        raise ValueError("Incomplete failure partition")
    return actual, (
        len(before),
        len(after),
        len(before - after),
        *(categories[k] for k in keys),
        len(after - before),
        len(estimated["both"]),
        len(actual["both"]),
        len(estimated["all"]),
        len(actual["all"]),
    )


def analyze(cut, study, arms):
    p = trial.CROSS
    data = trial.parent.crossed.cases
    qs = data.questions()
    index = data.pairs(qs)
    z = study.engine(cut).experiment().stage(p)
    z.checked(p, trial.RESET)
    rows = []
    scores = {}
    for a in arms:
        raw, h, *_ = z.checked(p, a)
        scores[a], stats = diagnostic(qs, index, raw, h)
        rows.append(row(cut, a, *stats))
    return rows, scores


def breakdown(rows):
    return table(
        "Cut/Edit/Sign/Right/Lost/Wrong/Format/Blank/Stop/Unfinished/Other/Gained/Sign sets/Sets/Sign all/All",
        rows,
        2,
    )


def compare(cut):
    trial.verify(cut, trial.CROSS)
    rows, scores = analyze(cut, trial, trial.ORDER[:-1])
    data = trial.parent.crossed.cases
    qs = data.questions()
    teacher = base.earlier.cross.measure(
        qs,
        [
            [q.uid, s.strip() if done else "", n, done, None]
            for q, (_, s, n, done) in zip(
                qs, data.reference().checked()["rows"], strict=True
            )
        ],
    )[0]
    changes = []
    for k in ("answer", "flip", "both", "all"):
        initial = scores[trial.RAW][k]
        ref = teacher[k]
        for a in fit.METHODS:
            right = scores[a][k]
            changes.append(
                row(
                    k,
                    a,
                    len(right),
                    len(ref),
                    len(right & ref),
                    len(ref - right),
                    len((right - initial) & ref),
                    len((initial - right) & ref),
                    len(initial - right),
                )
            )
    return [
        f"**Final state interventions for {cut}**",
        "",
        "Zero reproduced the signed-sum file exactly. Every intervention preserved the measured block 13 comparison on every question. The intact control and rollback reproduced the intact student.",
        "",
        *breakdown(rows),
        "Changes relative to Zero on short-budget teacher successes. Last includes all previously correct answers lost, including those the teacher missed.",
        "",
        *table("Unit/Edit/Right/Teacher/Kept/Missed/Gained/Lost/Last", changes, 2),
    ]


def report():
    body = []
    for cut in fit.CUTS:
        if trial.prior.marker(trial.CROSS, cut, trial.RESET).exists():
            body.extend(
                analyze(
                    cut,
                    trial.prior,
                    (trial.BASE, trial.prior.RAW, fit.solver.STATE, fit.solver.SIGNAL),
                )[0]
            )
    if not body:
        return []
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Sign predicts a token pair from the measured comparison using the known answer code. This diagnostic has access to the code and earns no deployment credit. Right scores actual generation. Lost counts correct predictions followed by unsuccessful answers. Wrong is an incorrect valid answer. Format uses a symbol from a different code. Blank is whitespace or empty text after emitting a token. Stop means immediate termination. Gained counts correct replies despite a failed sign prediction. Sets requires eight linked decisions and All requires all three codes.",
        "",
        *breakdown(body),
    ]
    rows = []
    for cut in fit.CUTS:
        if not fit.marker(cut).exists():
            continue
        doc = fit.checked(cut)
        size = trial.prior.source.fit.checked()["files"][cut]["bytes"]
        for a in fit.METHODS:
            _, leak, angle, err = doc[a]
            rows.append(
                row(
                    cut,
                    a,
                    size + fit.head(cut, a).stat().st_size,
                    fit.EXTRA,
                    f"{leak:.2e}",
                    f"{angle:.2e}",
                    f"{err:.4f}",
                )
            )
    if rows:
        out.extend(
            [
                "The new edit writes two directions into the last residual state. Common estimates the mean compression error, Format the difference between words and letters. Both combines them. Reversed negates the format direction. Principal uses two directions of greatest residual energy. Equal-size controls pad unused rows with zeroes.",
                "",
                "Bytes includes model, adapter and output file. Extra counts stored correction bytes. Drift measures the largest added coordinate on 96 protected command states. Cosine checks overlap with the comparison write vector. Error is the relative residual reconstruction error on fitting data. Tool performance requires separate generation.",
                "",
                *table("Cut/Edit/Bytes/Extra/Drift/Cosine/Error", rows, 2),
            ]
        )
    for cut in fit.CUTS:
        if not trial.marker(trial.CROSS, cut, trial.RESET).exists():
            continue
        z = isolated(base)
        z.trial = trial.engine(cut)
        z.fit = z.trial.fit
        for p in (trial.REPLAY, trial.TOOLS):
            if trial.marker(p, cut, trial.RESET).exists():
                trial.verify(cut, p)
        out.extend(
            [*compare(cut), *z.logic(trial.CROSS), *z.logic(trial.REPLAY), *z.tools()]
        )
    return out
