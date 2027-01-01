"""Aggregate training diagnostics, unrestricted actions and independent searches."""

import dense_scale_lookup_steps as steps
import dense_scale_lookup_trial as t
import dense_three_replication as three
from dense_channel_report import table
from followups import row

fit, tr, p = t.fit, t.tr, t.p
TITLE = "**Can a final projection preserve the decision to look up evidence?**"
THREE = "**Does separating the instruction from the answer code transfer?**"


def milestones():
    yield three.DONE
    for size in tr.SIZES:
        yield fit.marker(size)
        yield tr.marker(size, tr.TEST)
        for mode in (t.HELD, *t.TOOLS):
            yield t.marker(size, mode, fit.RESTORE)


def held(rows, expected):
    wins = [q[4] for q in rows]
    if len(wins) != 648 or len(expected) != 264:
        raise ValueError("Missing guards")
    out = {}
    for offset, label in enumerate(p.c.MODES):
        original = wins[offset:480:5]
        ok = {
            i
            for i, (winner, target) in enumerate(
                zip(original, expected[: p.COUNT], strict=True)
            )
            if winner == target
        }
        complete = {i for i in range(24) if all(4 * i + k in ok for k in range(4))}
        verdicts = {i for i in ok if i % 4 == 3}
        lookups = sum(win in p.GOLD[:2] for i, win in enumerate(original) if i % 4 != 3)
        out[label] = (lookups, len(ok - verdicts), verdicts, complete)
    return out, {
        i
        for i, (x, y) in enumerate(zip(wins[480:], expected[96:], strict=True))
        if x == y
    }


def passed(counts):
    for k in ("card first", "card last"):
        base = [fit.BASE, fit.GATE, fit.SOURCE]
        if k == "card first":
            base.extend([fit.MEAN, fit.SHIFT])
        if len(counts[fit.BOTH][k][3]) <= max(len(counts[m][k][3]) for m in base):
            return False
    return True


def held_table(size):
    if not t.marker(size, t.HELD, fit.RESTORE).is_file():
        return []
    t.checked(size, t.HELD, fit.RESTORE)
    expected = [q[1] for q in p.cases()[p.COUNT :]]
    used = {tuple(q) for q in p.samples(tr.TEST)[:480]}
    expected.extend(
        y
        for i, (q, y) in enumerate(p.states.checked()[p.states.HALF :])
        if i % 8 in (3, 5, 6, 7) and tuple(q) not in used
    )
    items, counts, other = [], {}, {}
    for name in (fit.BASE, *fit.arms(size)):
        counts[name], other[name] = held(t.checked(size, t.HELD, name), expected)
        for label, (requests, right, verdicts, complete) in counts[name].items():
            _, _, v, q = counts[fit.BASE][label]
            items.append(
                row(
                    name,
                    label,
                    requests,
                    right,
                    len(verdicts),
                    len(v - verdicts),
                    len(complete),
                    len(complete - q),
                    len(q - complete),
                )
            )
    completed = [
        row(k, len(h), len(h - other[fit.BASE]), len(other[fit.BASE] - h))
        for k, h in other.items()
    ]
    result = "passed" if passed(counts) else "failed"
    return [
        f"At {size} the combined edit {result} the held quartet requirement. Reopening the original adapter reproduced every recorded action score and winner. Each row has 72 prompts requiring lookup and 24 requiring a verdict. Right requires the correct opening token. Four counts all four correct in a linked set. Gains and losses are against Original. These are single-prompt replays.",
        "",
        *table(
            "Edit/Condition/Lookup/Right/Verdict/Lost verdict/Four/Gained/Lost",
            items,
            2,
        ),
        "Other completed histories. A correct decision requires the specific YES or NO token.",
        "",
        *table("Edit/Right of 168/Gained/Lost", completed, 1),
    ]


def tool_table(size, mode):
    if not t.marker(size, mode, fit.RESTORE).is_file():
        return []
    t.checked(size, mode, fit.RESTORE)
    teacher = t.service.source.previous.mm.entry.dense_report.teacher()[1]
    hits = {}
    outcomes = {}
    rows = []
    for name in (fit.BASE, *fit.arms(size)):
        scores, seq, data = t.checked(size, mode, name)
        s, r = hits[name] = [teacher[k] & scores[k] for k in ("search", "reading")]
        outcomes[name] = steps.stages(seq, data, teacher["search"], s)
        bs, br = hits[fit.BASE]
        rows.append(
            row(
                name,
                len(s),
                len(s - bs),
                len(bs - s),
                len(r),
                len(r - br),
                len(br - r),
                f"{sum(data[key]['seconds'] for key, _ in t.service.PANELS):.2f}",
                f"{sum(data['buffers'].values()):.1f}",
            )
        )
    return [
        f"Autonomous simulated tools for {size} under {mode}. The original action histories repeated on reload. Seconds totals timed inference for both panels. Buffers sums the reported model, adapter, KV and compute allocations in MiB.",
        "",
        *table(
            "Edit/Search of 188/Gained/Lost/Read of 48/Gained/Lost/Seconds/Buffers",
            rows,
            1,
        ),
        *steps.report(outcomes, fit.BASE),
    ]


def replication():
    if not three.DONE.is_file():
        return []
    rows = []
    for name, layer_results in three.checked().items():
        for layer, v in layer_results.items():
            values = v["shared_with_teacher"]
            changes = v["three_vs_two_on_teacher_successes"]["quartets"]
            for key in ("teacher", *three.m.METHODS):
                d = v["teacher"] if key == "teacher" else values[key]
                rows.append(
                    row(
                        name,
                        layer,
                        key,
                        d["answers"],
                        d["reversals"],
                        d["quartets"],
                        *(
                            v["by_family_shared"][kind][key]["quartets"]
                            for kind in sorted(v["by_family_shared"])
                        ),
                        *(
                            [changes["gained"], changes["lost"]]
                            if key == "three"
                            else ["", ""]
                        ),
                    )
                )
    types = sorted(v["by_family_shared"])
    if len(types) != 4:
        raise ValueError("Different task families")
    return [
        THREE
        + " [Protocol](ACTIVATIONS.md#does-separating-the-instruction-from-the-answer-code-transfer). Forced choices at 2.28B on two additional draws. Layer 17 was selected on training data. Layer 13 was selected on earlier diagnostic panels. Both were fixed before these two draws. The teacher row is the denominator. The other rows count retained successes. Family columns count complete sets. Gained and lost compare three factors with two.",
        "",
        *table(
            "Draw/Layer/Reader/Answers/Reversals/Four/"
            + "/".join(types)
            + "/Gained/Lost",
            rows,
            3,
        ),
    ]


def report():
    lines = []
    for size in tr.SIZES:
        if not fit.marker(size).is_file():
            continue
        doc = fit.checked(size)
        ref = tr.base(size)[1]
        items = [
            row(name, *(f"{x:.6f}" for x in doc["scores"][name]))
            for name in fit.arms(size)
        ]
        if not lines:
            lines.extend(
                [
                    TITLE
                    + " [Protocol](ACTIVATIONS.md#can-a-final-projection-preserve-the-decision-to-look-up-evidence). Lookup targets the change caused by a final-position swap at layer 24. Source targets the correct source margin. Both combines these at layer 25. Mean and Shift replace only the lookup targets. Copy transfers the larger student's lookup weights with the smaller student's source fit.",
                    "",
                    "Training diagnostics on the serialized factors. First two columns give squared error relative to no change. Verdict max measures the largest unintended change to YES or NO on training lookup histories. Guard max and RMS cover all four scores on 1,272 protected positions. All use the original normalization. Lower is better.",
                    "",
                ]
            )
        lines.extend(
            [
                f"At {size}, each file has {ref['parameters']:,} parameters and {ref['bytes']:,} bytes. The final-position intervention increased the lookup margin on {doc['positive']} of 72 lookup cases. The condition number of the source solve was {doc['cond']:.2f}.",
                "",
                *table(
                    "Edit/Lookup error/Source error/Verdict max/Guard max/Guard RMS",
                    items,
                    1,
                ),
                *held_table(size),
            ]
        )
        for mode in t.TOOLS:
            lines.extend(tool_table(size, mode))
    return lines + replication()
