"""Measure whether the last three attention and FFN blocks use a restored interaction."""

import math
from statistics import mean

import dense_scale_exchange_report as old
import dense_scale_factor_patch as trial
from dense_channel_report import table
from dense_joint_report import retained
from followups import row
from width_study import read

TITLE = "**Can the intact tail use an interaction restored at layer 22?**"
REFERENCE = "before"
INTENDED = "product"
OTHER = ("inverse", "mean", "premise", "instruction")
ARMS = (REFERENCE, *trial.a.LABELS, "inverse", "all")
UNITS = ("sign", "pair", "set")


def tally(qs, hits):
    if len(qs) != len(hits):
        raise ValueError("Wrong number of replies")
    by = trial.groups(qs)
    return (
        {i for i, ok in enumerate(hits) if ok},
        {
            (g, b)
            for g, ids in enumerate(by)
            for b in (0, 1)
            if hits[ids[b]] and hits[ids[b + 2]]
        },
        {g for g, ids in enumerate(by) if all(hits[i] for i in ids)},
    )


def teacher(qs, rows):
    answers = []
    for q, (uid, ans, _, done, _) in zip(qs, rows, strict=True):
        if q.uid != uid:
            raise ValueError("Mismatched teacher")
        answers.append(done and trial.response(q, ans) == trial.response(q, q.answer))
    return tally(qs, answers)


def evaluate(qs, records, arm):
    idx = trial.native.ARMS.index(arm)
    tokens = trial.tr.c.trace.x.TARGETS
    raw = []
    top = []
    outside = 0
    for q, line in zip(qs, records, strict=True):
        x = line[idx]
        yes, no = trial.a.SYMBOLS[q.code]
        y, n = tokens[yes], tokens[no]
        target = trial.response(q, q.answer)
        raw.append((x[yes] - x[no]) * target)
        top.append(x[10] == (y if target == 1 else n))
        outside += x[10] not in (y, n)
    product = [mean(raw[i] for i in ids) for ids in trial.groups(qs)]
    if not all(map(math.isfinite, product)):
        raise ValueError("Invalid contrasts")
    return (
        tally(qs, [v > 0 for v in raw]),
        tally(qs, top),
        outside,
        sum(p > 0 for p in product),
        mean(product),
    )


def passed(hits):
    x = hits[INTENDED]
    return all(len(x[2]) > len(hits[k][2]) for k in (REFERENCE, *OTHER)) and all(
        len(x[i]) >= len(hits[REFERENCE][i]) for i in (0, 1)
    )


def panel(m, name):
    records = trial.checked(m, name)
    qs = trial.tr.questions(name)
    qs2, rows, _ = old.references(name)
    if any(
        (p.uid, p.prompt, p.answer) != (q.uid, q.prompt, q.answer)
        for p, q in zip(qs, qs2, strict=True)
    ):
        raise ValueError("Changed panel")
    gold = teacher(qs, rows)
    data = {key: evaluate(qs, records, key) for key in ARMS}
    check = trial.a.checked()[m][name]["score"]
    before = data[REFERENCE]
    if check[:2] != [before[3], len(before[0][2])]:
        raise ValueError("Replay changed original counts")
    return data, gold, passed({k: v[0] for k, v in data.items()})


def report():
    main, changes, results = [], [], []
    for m in trial.FILES:
        statuses = []
        for name in trial.PANELS:
            path = trial.marker(m, name)
            if not path.is_file():
                continue
            data, gold, ok = panel(m, name)
            statuses.append(ok)
            results.append(
                row(
                    m,
                    name,
                    "pass" if ok else "fail",
                    f"{read(path)['data']['seconds']:.2f}",
                )
            )
            for key, (hits, top, outside, positive, margin) in data.items():
                main.append(
                    row(
                        m,
                        name,
                        key,
                        positive,
                        f"{margin:.5f}",
                        *map(len, hits),
                        *map(len, top),
                        outside,
                    )
                )
                if key in (INTENDED, "inverse", "all"):
                    for unit, oldset, newset, goal in zip(
                        UNITS, data[REFERENCE][0], hits, gold, strict=True
                    ):
                        changes.append(
                            row(
                                m,
                                name,
                                key,
                                unit,
                                len(goal),
                                *retained(oldset, newset, goal),
                            )
                        )
        if len(statuses) == 2:
            results.append(row(m, "both", "pass" if all(statuses) else "fail", "–"))
    if not main:
        return []
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#can-restoring-the-interaction-inside-layer-22-recover-decisions). Each draw contains 384 questions in 192 premise reversals and 96 crossed sets. The three answer codes repeat the same 32 underlying problems. This intervention uses all four related prompts and a padded student. Every untreated, self-write and rollback score had to match the original capture. Repeated inputs had to match in every condition.",
        "",
        "Each component replaces only that part of the residual at the final prompt position. Inverse subtracts the interaction correction. All writes the full donor vector at this position. Earlier tokens remain those of the recipient. Positive counts sets with a positive interaction in the resulting score difference. Mean gives its average in logit units. The first three accuracy columns use strict signs between the two options. The next three use the top token across the vocabulary. Outside counts winners beyond either symbol. These are first-token diagnostics.",
        "",
        *table(
            "File/Panel/Arm/Positive/Mean/Signs/Pairs/Sets/Top/Top pairs/Top sets/Outside",
            main,
            3,
        ),
        "Changes among teacher successes using the two-symbol signs. A sign is one question.",
        "",
        *table(
            "File/Panel/Arm/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            changes,
            4,
        ),
        "Pass requires more complete sets with Product than with the original, each other single component and Inverse. Neither individual signs nor pairs may fall from the original. Time includes all nine conditions with repeats.",
        "",
        *table("File/Panel/Result/Seconds", results, 3),
    ]
