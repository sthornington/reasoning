"""Check per-question predictions against loaded weights and independent responses."""

from statistics import mean

import dense_three_gate_report as gate
import dense_three_tail_report as paired
import dense_three_transport as trial
from dense_channel_report import table
from followups import row

fit = trial.fit
TITLE = "**Can recorded activations predict what an edit will do?**"
ANCHOR = "can-recorded-activations-predict-what-an-edit-will-do"


def milestones():
    yield trial.READY
    yield trial.marker(fit.RESET)


def groups(qs):
    other = gate.r.opposite(qs)
    for k in trial.data.KINDS:
        ids = [i for i, q in enumerate(qs) if q.kind == k]
        outer = {i for i in ids if qs[i].limit != 1}
        split = {i for i in ids if qs[i].answer != qs[other[i]].answer}
        same = set(ids) - split - outer
        if outer & split or (len(outer), len(split), len(same)) != (768, 192, 192):
            raise ValueError("Unmatched numerical design")
        yield k, ids, outer, split, same


def correct(qs, text):
    return {
        i
        for i, (q, reply) in enumerate(zip(qs, text, strict=True))
        if q.answer == reply
    }


def relative(qs, before, after):
    differences = [
        sum(
            int(i in after) - int(i in before)
            for i, q in enumerate(qs)
            if q.world == world
        )
        for world in range(8)
    ]
    return [
        len(after - before),
        len(before - after),
        *paired.clustered(differences),
        sum(x > 0 for x in differences),
        sum(x < 0 for x in differences),
    ]


def breakdown(qs, values, source):
    rows = []
    for k, ids, outer, split, same in groups(qs):
        scores = {arm: correct(qs, text) & set(ids) for arm, text in values.items()}
        for arm, hit in scores.items():
            before = scores[fit.SHORT]
            rows.append(
                row(
                    source,
                    k,
                    arm,
                    len(hit),
                    len(hit & outer),
                    len(hit & split),
                    len(hit & same),
                    *relative(qs, before, hit),
                )
            )
    return table(
        "Measure/Task/File/Right/Outer/Switch/Stable/Plus/Minus/Net/Low/High/Better/Worse",
        rows,
        3,
    )


def fidelity(qs, predictions, observations, replies):
    rows = []
    for kind, ids, *_ in groups(qs):
        for arm in trial.ARMS:
            pred, obs = predictions[arm], observations[arm]
            if len(pred) != len(qs) or len(obs) != len(qs):
                raise ValueError("Wrong number of scores")
            err = [abs(pred[i] - obs[i]) for i in ids]
            sign = gate.signs(qs, pred)
            actual = gate.signs(qs, obs)
            good = correct(qs, actual) & set(ids)
            answers = correct(qs, replies[arm]) & set(ids)
            rows.append(
                row(
                    kind,
                    arm,
                    f"{mean(err):.6f}",
                    f"{max(err):.6f}",
                    sum(sign[i] != actual[i] for i in ids),
                    len(good),
                    len(answers),
                    len(good - answers),
                    len(answers - good),
                )
            )
    return table(
        "Task/File/Mean error/Max error/Sign changes/Good signal/Right answer/Lost/Recovered",
        rows,
        2,
    )


def transfer(qs, teacher, replies):
    rows = []
    for k, ids, *_ in groups(qs):
        ref = correct(qs, teacher) & set(ids)
        before = correct(qs, replies[fit.SHORT])
        score = {key: paired.score.comparisons(qs, a)[k] for key, a in replies.items()}
        goal = paired.score.comparisons(qs, teacher)[k]
        for arm, text in replies.items():
            keep = correct(qs, text) & ref
            count = paired.query_totals(score[fit.SHORT], score[arm], goal)
            rows.append(
                row(
                    k,
                    arm,
                    len(ref),
                    len(keep),
                    len(ref - keep),
                    len(keep - before),
                    len((before & ref) - keep),
                    *count[:5],
                )
            )
    return table(
        "Task/File/Teacher/Kept/Missed/Gained/Lost/Teacher switch/Kept/Teacher stable/Kept/Pairs kept",
        rows,
        2,
    )


def report():
    if not trial.READY.is_file():
        return []
    qs = trial.data.trial.stage(trial.PANEL).cases.questions()
    pred = trial.checked()
    estimates = {k: gate.signs(qs, v) for k, v in pred.items()}
    lines = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Diagnostic panel previously used for gate swaps. All 2,304 prompts are separate from the teacher calibration. The forecast uses recorded Quiet inputs and the actual differences in four saved value rows. Each answer is predicted by the sign of the first decision signal.",
        "",
        "Out of 1,152 trials per task, 768 use cutoffs outside both quantities. Of the remaining 384, half require a switch and half require the same answer when the requested name changes. Each prompt counts once. Plus, Minus and Net compare with Rapid. Low and High are the middle 95% of net changes resampling eight whole scenarios. Better and Worse count scenarios with a positive or negative difference.",
        "",
        *breakdown(qs, estimates, "predicted"),
    ]
    if trial.marker(fit.RESET).is_file():
        trial.actual(fit.RESET)
        observations, replies = {}, {}
        for arm in trial.ARMS:
            records, h = trial.actual(arm)[:2]
            observations[arm] = h
            replies[arm] = gate.answers(records)
        teacher = [
            text.strip() if done else ""
            for _, text, _, done in trial.data.trial.fresh.reference().checked()["rows"]
        ]
        lines.extend(
            [
                "Deployed results. Quiet reuses its earlier verified run. Matched and its restoration reproduced the earlier responses and signals. Error is the absolute difference between predicted and observed scalar. Sign changes count disagreement between them. Lost and Recovered compare actual signed decisions with final replies.",
                "",
                *fidelity(qs, pred, observations, replies),
                *breakdown(qs, replies, "reply"),
                "Teacher successes at the same 24-token limit. Gains and losses compare each file with Rapid. Pairs require two right answers when only the requested name changes.",
                "",
                *transfer(qs, teacher, replies),
            ]
        )
    return lines
