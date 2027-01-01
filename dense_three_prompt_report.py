"""Separate held-out response errors from real decisions on the reloaded files."""

from dense_three_group_screen import GROUP  # isort: skip

import dense_three_prompt_trial as trial
import dense_three_stream_report as existing
from dense_action_parent import isolated
from dense_channel_report import table
from followups import row

fit, plan = trial.fit, trial.plan
TITLE = "**Does protecting earlier prompt positions improve real cuts?**"
ANCHOR = "does-protecting-earlier-prompt-positions-improve-real-cuts"


def milestones():
    yield plan.READY
    yield fit.READY
    for panel in trial.PANELS:
        yield trial.marker(panel, fit.RESET)


def calibration(doc):
    rows = []
    for a, (_, n) in plan.EDITS.items():
        ids, _, held, repeat = doc[a]
        shared = len(set(map(tuple, ids)) & set(map(tuple, doc[plan.LAST + str(n)][0])))
        rows.append(
            row(
                a,
                n,
                shared,
                repeat if repeat is not None else "—",
                *(f"{x:.2%}" for x in held),
            )
        )
    return [
        f"Each group contains {GROUP} channels. All candidates protect the first block. Spared uses the earlier final-position ranking. History uses the same number of cuts per block and adds the preceding positions to its objective. Shuffled is their common random control. Spread uses the largest estimated local error to redistribute the cuts while matching the byte budget. Control randomizes its choices within each block.",
        "",
        "Shared counts groups also chosen by Spared. Repeat is the overlap of selections fitted separately with two random projections of the earlier tokens. The five relative errors use held-out calibration states. Final and Past split the reasoning prompt, Change uses a final-position evidence contrast and the two Command columns split command histories. Worst is the largest single-block error across all measurements and either projection.",
        "",
        *table(
            "File/Groups/Shared/Repeat/Final/Change/Command final/Past/Command past/Worst",
            rows,
            1,
        ),
    ]


def subset(items):
    return {k for k in items if k[1] in (5, 6, 7)}


def compare(scores, teacher):
    rows, changes = [], []
    for unit in ("answer", "both", "all"):
        ref = subset(teacher[unit])
        base = subset(scores[fit.BASE][unit])
        for a in fit.ORDER[:-1]:
            hits = subset(scores[a][unit])
            rows.append(
                row(
                    unit,
                    a,
                    len(hits),
                    len(ref),
                    len(hits & ref),
                    len(ref - hits),
                    len((hits - base) & ref),
                    len((base - hits) & ref),
                )
            )
        for n in plan.BUDGETS:
            for after, before in [
                (plan.HISTORY, plan.LAST),
                (plan.HISTORY, plan.RANDOM),
                (plan.SPREAD, plan.HISTORY),
                (plan.SPREAD, plan.CONTROL),
            ]:
                a, b = after + str(n), before + str(n)
                x, y = [subset(scores[arm][unit]) & ref for arm in (a, b)]
                changes.append(
                    row(
                        unit,
                        a,
                        b,
                        len(x & y),
                        len(x - y),
                        len(y - x),
                        len(ref - (x | y)),
                    )
                )
    return rows, changes


def other():
    p = trial.CROSS
    if not trial.marker(p, fit.RESET).exists():
        return []
    z = trial.experiment().stage(p)
    z.checked(p, fit.RESET)
    data = trial.parent.crossed.cases
    qs = data.questions()
    teacher = data.reference().checked()["rows"]
    prev = existing.previous.earlier
    measure = prev.earlier.cross.measure
    gold = measure(
        qs,
        [
            [q.uid, text, n, done, None]
            for q, (_, text, n, done) in zip(qs, teacher, strict=True)
        ],
    )[0]
    if sum(k[1] in (5, 6, 7) for k in data.pairs(qs)) != 576:
        raise ValueError("Unexpected replication split")
    scores = {
        a: measure(qs, prev.prev.direct.score.bridge.decode(qs, z.checked(p, a)[0]))[0]
        for a in fit.ORDER[:-1]
    }
    rows, changes = compare(scores, gold)
    return [
        "Twelve scenarios outside all three CPU pilots. These 576 decisions come from the existing relevance panel. Both requires eight linked answers and All requires the set under all three answer codes. Changes compare with the original and count direct 120B teacher successes only.",
        "",
        *table("Unit/File/Right/Teacher/Kept/Missed/Gained/Lost", rows, 2),
        "Pairwise comparison on the same teacher successes outside the pilots.",
        "",
        *table("Unit/After/Before/Shared/Gained/Lost/Neither", changes, 3),
    ]


def report():
    if not plan.READY.exists():
        return []
    body = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        *calibration(plan.checked()),
    ]
    if not fit.READY.exists():
        return body
    files = isolated(existing)
    files.fit = fit
    scores = isolated(existing.previous.earlier)
    scores.fit, scores.trial = fit, trial
    return [
        *body,
        *files.sizes(fit.checked()),
        *other(),
        *scores.logic(trial.CROSS),
        *scores.logic(trial.REPLAY),
        *scores.tools(),
    ]
