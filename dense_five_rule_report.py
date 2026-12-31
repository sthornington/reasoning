"""Compare all frozen systems on the same sealed five-statement cases."""

import dense_five_rule as f
import dense_parallel_report as budget
import dense_rule_deadline_report as deadline
import dense_turn_pairs as boot
from followups import row

TITLE = "### Does the rotated direction transfer to five clues?"
KEYS = ("count", "equivalent", "groups", "one", "four", "answers")


def measure(questions, answers):
    if len(questions) != 224 or len(answers) != 224:
        raise ValueError("Missing answers")
    f.validate(questions)
    solved = {
        i
        for i, (q, label) in enumerate(zip(questions, answers, strict=True))
        if label == q.answer.casefold()
    }
    return {
        "answers": solved,
        "one": {i for i in solved if questions[i].required == 1},
        "four": {i for i in solved if questions[i].required == 4},
        "count": {j for j in range(0, 224, 2) if {j, j + 1} <= solved},
        "equivalent": {j for j in range(224) if j % 4 < 2 and {j, j ^ 3} <= solved},
        "groups": {j for j in range(0, 224, 4) if set(range(j, j + 4)) <= solved},
    }


def format_check(qs, rows):
    table = []
    for arm, values in rows:
        names, kinds = zip(
            *(deadline.unwrapped(q.names, v) for q, v in zip(qs, values, strict=True)),
            strict=True,
        )
        score = measure(qs, names)
        if not table:
            if arm != "120B":
                raise ValueError("Teacher reference required first")
            target = score
        table.append(
            row(
                arm,
                kinds.count("boxed"),
                kinds.count("repeated"),
                len(score["answers"]),
                *(
                    len(score[key] & target[key])
                    for key in ("answers", "count", "equivalent", "groups")
                ),
            )
        )
    return [
        "The secondary format check uses the same two exceptions for every model. Shared counts use the teacher under the same rule. Primary scores above remain strict.",
        "",
        "| File | Boxed | Repeated | Correct | Shared answers | Shared changes | Shared equivalent | Shared groups |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
    ]


def report():
    if not f.INPUTS.exists():
        return []
    panel = f.study()
    qs = panel[0]
    parts = [
        TITLE,
        "",
        "The [confirmation set](ACTIVATIONS.md#will-the-same-edit-transfer-to-five-clues) has 56 groups with five clues. Asking for one or four true statements must give different names. Reversing the clues and the requested count together must preserve the answer. The files and both controller choices were fixed before any answers were generated. The teacher and students have the same 768-token allowance with a final answer reserve.",
        "",
        "Before the first teacher run we added a [secondary format check](ACTIVATIONS.md#can-output-format-account-for-the-teacher-gap) for agreeing names across a closing marker or a single boxed name. The primary comparison still requires the exact name.",
        "",
    ]
    if not f.TEACHER.exists():
        return parts + ["The independent teacher decisions are pending.", ""]
    answers, doc = f.teacher(panel)
    gold = measure(qs, answers)
    responses = [("120B", answers)]
    totals = [row("120B", *(len(gold[key]) for key in KEYS))]
    retained, costs = [], []
    scores = {}
    for arm in f.ARMS:
        if not f.marker(arm).exists():
            continue
        cfg, answers, runs = f.checked(arm, panel)
        responses.append((arm, answers))
        hits = measure(qs, answers)
        scores[arm] = hits
        totals.append(row(arm, *(len(hits[key]) for key in KEYS)))
        for k in KEYS:
            retained.append(
                row(
                    arm, k, len(gold[k]), len(gold[k] & hits[k]), len(gold[k] - hits[k])
                )
            )
        changed = sum(map(bool, runs[f.ref.b.CHANGED]["divergence"]))
        for mode in f.p.ORDERS:
            params = 2632173568 if arm == f.ref.LOCAL else 3245718528
            costs.append(
                row(
                    arm,
                    mode,
                    changed,
                    f"{params:,}",
                    f"{cfg['bytes']:,}",
                    *budget.cost(runs[mode]),
                )
            )
    parts.extend(
        [
            f"The teacher used {sum(x[2] for x in doc['rows']):,} positions in {sum(doc['seconds']):,.2f} seconds. Count and equivalent are pairs. Groups require all four responses. A change of student path on shuffling disqualifies the response.",
            "",
            "| File | Count /112 | Equivalent /112 | Groups /56 | One /112 | Four /112 | Answers /224 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *totals,
            "",
        ]
    )
    if retained:
        parts.extend(
            [
                "| File | Test | Teacher | Kept | Missing |",
                "|---|---|---:|---:|---:|",
                *retained,
                "",
                "| File | Order | Path changes | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *costs,
                "",
            ]
        )
    if f.m.NEW in scores and len(scores) > 1:
        draws = boot.samples(tuple(q.domain for q in qs[::4]))
        rows = [
            row(arm, k, *boot.difference(v[k], scores[f.m.NEW][k], gold[k], draws))
            for arm, v in scores.items()
            if arm != f.m.NEW
            for k in KEYS
        ]
        parts.extend(
            [
                "Every comparison uses teacher successes only. Net and the paired bootstrap interval use percentage points and resample whole groups within each class. An empty teacher denominator leaves the effect unmeasured.",
                "",
                "| Baseline | Set | Teacher | Before | Rotated | Gained | Lost | Net | 95% interval |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return parts + format_check(qs, responses)
