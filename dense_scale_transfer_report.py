"""Measure reversal, instruction and teacher retention on the sealed transfer tasks."""

from collections import Counter

import dense_scale_recipient_trial as old
import dense_scale_transfer as t
from dense_channel_report import table
from dense_joint_report import retained
from dense_switch_fit import response
from followups import row

s, c = t.s, t.c
START = "**Does the two-channel repair transfer to different problems?**"
UNITS = ("answer", "reversal", "both", "complete")
LABELS = {c.BASE: "fit", t.REF: "uncut"}


def score(qs, rows, kinds):
    valid = 0
    ids = set()
    keys = set()
    right = set()
    wrong = set()
    for q, (uid, text, _, done, _) in zip(qs, rows, strict=True):
        if q.uid != uid:
            raise ValueError("Mismatched order")
        if q.kind not in kinds:
            continue
        key = (q.group, q.code, q.direction, q.side)
        if key in keys or uid in ids:
            raise ValueError("Repeated prompt")
        keys.add(key)
        ids.add(uid)
        sign = response(q, text) if done else 0
        if sign:
            valid += 1
            (right if sign == response(q, q.answer) else wrong).add(key)
    if not keys or any(
        (g, k, rule, side) not in keys
        for g in {a[0] for a in keys}
        for k in s.CODES
        for rule in (0, 1)
        for side in (0, 1)
    ):
        raise ValueError("Missing group")

    def paired(items):
        return {
            (g, k, rule)
            for g, k, rule, side in items
            if side and (g, k, rule, 0) in items
        }

    pairs = paired(right)
    full = {(g, k) for g, k, r in pairs if r and (g, k, 0) in pairs}
    complete = {g for g, n in Counter(g for g, k in full).items() if n == 3}
    return [
        len(keys),
        valid,
        len(right),
        len(pairs),
        len(paired(wrong)),
        len(full),
        len(complete),
    ], dict(zip(UNITS, (right, pairs, full, complete), strict=True))


def movements(records, base, label, gold=None):
    for unit in UNITS:
        x, y = (records[m][1][unit] for m in (base, label))
        if gold is not None:
            goal = gold[1][unit]
            yield unit, [len(goal), *retained(x, y, goal)]
        else:
            yield unit, [len(x), len(y), len(x & y), len(y - x), len(x - y)]


def comparisons():
    q = old.previous.prior
    results = []
    invalid = []
    for name in [q.FIRST, q.SECOND]:
        m = old.experiment().panel(name)
        if not m.marker(c.RESET).is_file():
            continue
        z = m.stage()
        z.checked(c.RESET)
        fit = old.previous.experiment().panel(name).stage()
        fit.checked(c.RESET)
        qs = m.old.s.study()[s.TEST]
        kinds = m.old.s.KINDS
        records = {}
        for k in old.d.ARMS:
            answers = z.checked(k)["rows"]
            counts, units = score(qs, answers, kinds)
            records[k] = counts, units
            stopped = Counter()
            for prompt, (_, text, length, done, _) in zip(qs, answers, strict=True):
                if not done:
                    if length != 24:
                        raise ValueError("Unexpected unfinished length")
                    stopped[prompt.code] += 1
            invalid.append(
                row(
                    name,
                    k,
                    *(stopped[key] for key in ("word", "ab", "ba")),
                    counts[0] - counts[1] - sum(stopped.values()),
                )
            )
        records["fit"] = score(qs, fit.checked("fit")["rows"], kinds)
        for base in ("fit", "silent"):
            for unit, counts in movements(records, base, "own"):
                results.append(row(name, base, unit, *counts))
    if not results:
        return []
    return [
        "The protected unit edit compared directly with the unchanged and muted 2.28B controls on the earlier panels. Both requires both premise reversals for the same problem and format under opposite instructions. Complete requires all twelve answers per problem. Shared counts identical successes.",
        "",
        *table("Panel/Reference/Unit/Before/After/Shared/Gained/Lost", results, 3),
        "Unfinished replies at the 24-token limit by response format. Other counts completed replies outside the allowed options.",
        "",
        *table("Panel/File/Word/AB/BA/Other", invalid, 2),
    ]


def report():
    lines = comparisons()
    if not t.SEAL.exists():
        return lines
    z = t.student()
    teacher = t.teacher()
    gold = teacher.checked(s.TEST) if teacher.marker(s.TEST).exists() else None
    qs = t.panel().study()[s.TEST]
    rows, costs, diff, shared = [], [], [], []
    families = {k: (k,) for k in t.KINDS}
    families.update(changed=t.KINDS[1:], all=t.KINDS)
    targets = {}
    if gold:
        for name, kinds in families.items():
            targets[name] = score(qs, gold["rows"], kinds)
            rows.append(row(t.TEACHER, t.LONG, name, *targets[name][0]))
        costs.append(
            row(
                t.TEACHER,
                t.LONG,
                sum(a[2] for a in gold["rows"]),
                "—",
                f"{sum(gold['seconds']):.2f}",
            )
        )
    for mode in (t.DIRECT, t.LONG):
        if not z.marker(c.RESET, mode).is_file():
            continue
        z.checked(c.RESET, mode)
        docs = {LABELS.get(m, m): z.checked(m, mode) for m in t.ARMS[:-1]}
        for label, doc in docs.items():
            costs.append(
                row(
                    label,
                    mode,
                    sum(a[2] for a in doc["rows"]),
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for name, kinds in families.items():
            records = {k: score(qs, v["rows"], kinds) for k, v in docs.items()}
            for label, item in records.items():
                rows.append(row(label, mode, name, *item[0]))
                if gold:
                    for unit, vals in movements(records, "uncut", label, targets[name]):
                        shared.append(row(label, mode, name, unit, *vals))
                if label != "own":
                    for unit, vals in movements(records, label, "own"):
                        diff.append(row(label, mode, name, unit, *vals))
    if not rows:
        return lines
    lines += [
        START
        + " [Design](ACTIVATIONS.md#will-the-recipient-edit-transfer-to-new-problems). Direct allows 24 tokens. Reserve allows 768. Changed pools the three new families, withholding the parcel control. Right and Wrong count both sides of a premise reversal. Both requires correct reversals under opposite instructions at a fixed code. Complete requires all twelve replies. Every student panel ends with an exact reload of Fit.",
        "",
        *table(
            "File/Mode/Family/Asked/Valid/Correct/Right/Wrong/Both/Complete", rows, 3
        ),
        "The protected unit edit compared with each reference using the same allowance.",
        "",
        *table("Reference/Mode/Family/Unit/Before/After/Shared/Gained/Lost", diff, 4),
        "Generation costs exclude model load. Memory counts reported buffers.",
        "",
        *table("File/Mode/Tokens/MiB/Seconds", costs, 2),
    ]
    if shared:
        lines += [
            "Matches on the teacher's own successes. Before means the uncut 2.98B student. Neither counts teacher successes missed by both.",
            "",
            *table(
                "File/Mode/Family/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
                shared,
                4,
            ),
        ]
    return lines
