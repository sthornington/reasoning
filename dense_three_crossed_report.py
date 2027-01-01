"""Score a switch and an invariant answer for the very same change in evidence."""

from itertools import product

import dense_three_crossed_trial as trial
from dense_action_parent import isolated
from dense_channel_report import table
from dense_three_tail_report import clustered
from followups import row

data, fit = trial.cases, trial.fit
prev = fit.tx.previous
TEACHER = prev.TEACHER
TITLE = "**Can the student tell when the same evidence change should be ignored?**"
ANCHOR = "can-the-student-tell-when-the-same-evidence-change-should-be-ignored"
UNITS = ("answer", "flip", "stable", "joined", "both", "all")


def milestones():
    yield data.DEST
    yield trial.marker(fit.FULL)
    yield trial.marker(fit.RESET)


def measure(qs, records):
    idx = data.pairs(qs)
    values = []
    for q, (uid, text, _, done, _) in zip(qs, records, strict=True):
        if q.uid != uid:
            raise ValueError("Mismatched answer order")
        values.append(prev.score.response(q, text) if done else 0)
    correct = {
        k
        for k, i in idx.items()
        if values[i] == prev.score.response(qs[i], qs[i].answer)
    }
    hits = {unit: set() for unit in UNITS}
    hits["answer"] = correct
    spurious = set()
    for family, n, axis, fixed, rule, code in product(
        data.panel.FAMILIES, range(8), range(2), range(2), range(2), data.s.CODES
    ):
        key = (family, n, axis, fixed, rule, code)
        for query in range(2):
            pair = [
                (family, n, side, fixed, query, rule, code)
                if axis == 0
                else (family, n, fixed, side, query, rule, code)
                for side in range(2)
            ]
            a, b = [idx[p] for p in pair]
            if (qs[a].answer != qs[b].answer) != (axis == query):
                raise ValueError("Wrong matched counterfactual")
            if all(k in correct for k in pair):
                hits["flip" if query == axis else "stable"].add(key)
            if query != axis and values[a] * values[b] == -1:
                spurious.add(key)
    hits["joined"] = hits["flip"] & hits["stable"]
    hits["both"] = {
        (f, n, a, h, c)
        for f, n, a, h, r, c in hits["joined"]
        if r and (f, n, a, h, 0, c) in hits["joined"]
    }
    hits["all"] = {
        k[:-1]
        for k in hits["both"]
        if all((*k[:-1], c) in hits["both"] for c in data.s.CODES)
    }
    return hits, spurious


def compare(qs, answers, signals):
    scores = {a: measure(qs, items) for a, items in answers.items()}
    target = scores[TEACHER][0]
    rows, overlap, paired, transfer, errors = [], [], [], [], []
    for a, (out, spurious) in scores.items():
        rows.append(row(a, *(len(out[k]) for k in UNITS), len(spurious)))
        if a == TEACHER:
            continue
        raw = prev.run.repair.earlier.previous.gate.signs(qs, signals[a])
        internal = measure(
            qs, [[q.uid, t, 1, True, None] for q, t in zip(qs, raw, strict=True)]
        )[0]
        for k in UNITS:
            teacher = target[k]
            keep = out[k] & teacher
            base = scores[fit.BASE][0][k] & teacher
            overlap.append(
                row(
                    a,
                    k,
                    len(teacher),
                    len(internal[k] & teacher),
                    len(keep),
                    len(teacher - keep),
                    len(keep - base),
                    len(base - keep),
                )
            )
    for a, b in [
        (trial.LONG, fit.FULL),
        (fit.FULL, fit.FIRST),
        (fit.RANDOM, fit.FIRST),
        (fit.NULL, fit.FIRST),
        (fit.BASE, fit.FULL),
    ]:
        if a not in scores or b not in scores:
            continue
        for k in UNITS:
            first, second = scores[a][0][k], scores[b][0][k]
            transfer.append(
                row(
                    a,
                    b,
                    k,
                    len(first),
                    len(first & second),
                    len(first - second),
                    len(second - first),
                )
            )
        for family in data.panel.FAMILIES:
            old_errors, new_errors = (
                {t for t in scores[x][1] if t[0] == family} for x in (a, b)
            )
            errors.append(
                row(
                    family,
                    a,
                    b,
                    len(old_errors),
                    len(new_errors),
                    len(new_errors - old_errors),
                    len(old_errors - new_errors),
                )
            )
            for k in ("answer", "joined", "both"):
                scope = {t for t in target[k] if t[0] == family}
                old = scope & scores[a][0][k]
                new = scope & scores[b][0][k]
                delta = [0] * 8
                for key in old ^ new:
                    delta[key[1]] += 1 if key in new else -1
                paired.append(
                    row(
                        family,
                        k,
                        a,
                        b,
                        len(scope),
                        len(old),
                        len(new),
                        len(new - old),
                        len(old - new),
                        *clustered(delta),
                    )
                )
    return [
        "Each of 32 scenarios contributes 48 prompts. Flip and Stable count correct pairs out of 768. Joined requires both pairs for the same evidence change. Both requires Joined for both instructions out of 384. All requires both instructions and three answer codes out of 128. False flips count changes between valid choices on the stable pairs.",
        "",
        *table("File/Answer/Flip/Stable/Joined/Both/All/False flips", rows, 1),
        "Teacher successes. Signal uses the block 13 comparison. Kept uses the completed reply. Gains and losses compare with Late.",
        "",
        *table("File/Unit/Teacher/Signal/Kept/Missed/Gained/Lost", overlap, 2),
        "All cases including teacher errors. Ridge19 and Ridge have identical comparison weights and signals.",
        "",
        *table("From/To/Unit/Before/Kept/Lost/Gained", transfer, 3),
        "Within teacher successes by task. Low and High are the middle 95% of the net change from resampling eight whole scenarios within each task.",
        "",
        *table(
            "Task/Unit/From/To/Teacher/Before/After/Gained/Lost/Net/Low/High", paired, 4
        ),
        "False flips among 192 stable pairs per task, including cases the teacher missed. An invalid response does not count as a false flip or as a correct stable pair.",
        "",
        *table("Task/From/To/Before/After/New/Removed", errors, 3),
    ]


def report():
    p = trial.PANEL
    if not data.DEST.exists() or not trial.marker(fit.FULL).exists():
        return []
    z = trial.stage()
    complete = trial.marker(fit.RESET).exists()
    if complete:
        z.checked(p, fit.RESET)
    qs = data.questions()
    answers = {
        TEACHER: [
            [q.uid, t.strip() if done else "", n, done, data.panel.t.DIRECT]
            for q, (_, t, n, done) in zip(
                qs, data.reference().checked()["rows"], strict=True
            )
        ]
    }
    cost = isolated(prev.cost)
    cost.trial, cost.gain = z, z.gain
    signals = {}
    runtime = []
    for a in trial.ORDER[:-1] if complete else trial.ORDER[:3]:
        items, h, sec, rss = z.checked(p, a)
        signals[a] = h
        answers[a] = prev.direct.score.bridge.decode(qs, items)
        runtime.append(cost.cost(p, a, sec, rss, len(qs)))
    return [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        "Previously unseen matched questions with independent generation. Ridge19 is the uncut 19-block parent of Ridge. "
        + (
            "Reopening Late reproduced every response and comparison."
            if complete
            else "Interim results. The additional controls and final reopening of Late are pending."
        ),
        "",
        *compare(qs, answers, signals),
        *cost.cost_table(runtime),
    ]
