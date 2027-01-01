"""Account for actual arithmetic changes, irrelevant facts and cue reversals separately."""

from collections import Counter
from functools import cache

import dense_three_digit_trial as study
import dense_three_select_report as old
from dense_channel_report import table
from dense_switch_fit import response
from followups import row
from skills_probe import digest

trial, data, fit = study.trial, study.data, study.fit
TITLE = "**Can changing the final digits fool the five-row selector?**"
ANCHOR = "can-changing-the-final-digits-fool-the-five-row-selector"
BOTH = "both"
UNITS = ("answer", "amount", "boundary", "stable", "irrelevant", "sets")


def milestones():
    yield data.READY
    yield data.DEST
    for p in data.PANELS:
        for c in fit.CUTS:
            yield trial.marker(p, c, fit.RESET)


@cache
def comparisons():
    """Each cube varies the two records and the cutoff, holding the question fixed."""
    cubes = {}
    axes = []
    for k in tuple(data.keys()):
        group = k.task, k.scenario, k.query, k.rule, k.code
        cubes.setdefault(group, []).append(k)
        for i, field in enumerate(("first", "second", "threshold")):
            if getattr(k, field):
                continue
            high = k._replace(**{field: 1})
            changed = data.predicate(k) != data.predicate(high)
            if i < 2 and i != k.query:
                if changed:
                    raise ValueError("Other record changed the answer")
                unit = "irrelevant"
            elif not changed:
                unit = "stable"
            else:
                unit = "boundary" if i == 2 else "amount"
            axes.append((unit, k, high))
    if any(len(v) != 8 for v in cubes.values()) or len(cubes) != 192:
        raise ValueError("Expected two records and two boundaries")
    for task in data.TASKS:
        counts = Counter(u for u, k, _ in axes if k.task == task)
        if counts != {"amount": 192, "boundary": 192, "stable": 384, "irrelevant": 384}:
            raise ValueError("Unbalanced contrasts")
    return axes, cubes


def measure(panel, records):
    qs = data.questions()[data.section(panel)]
    decisions = {}
    hits = {u: set() for u in UNITS}
    for k, q, (uid, text, _, done, _) in zip(data.keys(), qs, records, strict=True):
        if uid != q.uid:
            raise ValueError("Reply order changed")
        ans = response(q, text) if done else 0
        verdict = ans * (2 * k.rule - 1)
        decisions[k] = verdict
        if verdict == 2 * q.side - 1:
            hits["answer"].add(k)
    axes, cubes = comparisons()
    for unit, k, v in axes:
        if k in hits["answer"] and v in hits["answer"]:
            hits[unit].add((k.task, k.scenario, k, v))
    for group, ks in cubes.items():
        if all(k in hits["answer"] for k in ks):
            hits["sets"].add(group)
    return hits, decisions


def changes(before, after, task):
    """Positions are identical across panels. Each truth stays constant."""
    counts = Counter()
    for k in tuple(data.keys()):
        if k.task != task:
            continue
        x, y = before[k], after[k]
        truth = 2 * int(data.predicate(k)) - 1
        amount = data.values(k, data.INSIDE)[0][k.query]
        cue = 1 if amount % 10 > 5 else -1
        if x not in (-1, 0, 1) or y not in (-1, 0, 1):
            raise ValueError("Unrecognized comparison sign")
        if not x or not y:
            counts["invalid"] += 1
        elif x == y:
            counts["right" if x == truth else "wrong"] += 1
        else:
            counts["cue" if x == cue else "opposite"] += 1
    if sum(counts.values()) != 768:
        raise ValueError("Missing aligned questions")
    return [counts[a] for a in ("right", "wrong", "cue", "opposite", "invalid")]


def teacher():
    rows = data.reference().checked()["rows"]
    out = {}
    for p in data.PANELS:
        examples = data.questions()[data.section(p)]
        records = []
        for q, (uid, text, n, done) in zip(
            examples, rows[data.section(p)], strict=True
        ):
            if uid != digest((data.s.SYSTEM, q.prompt)):
                raise ValueError("Teacher addressed different problems")
            records.append([q.uid, text, n, done, None])
        out[p] = measure(p, records)
    return out


def gather(c):
    outputs = {}
    costs = []
    for p in data.PANELS:
        if not trial.marker(p, c, fit.RESET).exists():
            continue
        err = study.verify(p, c)
        z = trial.stage(p, c)
        qs = data.questions()[data.section(p)]
        for a in trial.ORDER[:-1]:
            raw, _, seconds, rss = z.checked(p, a)
            decoded = old.paired.bridge.decode(qs, raw)
            outputs.setdefault(a, {})[p] = measure(p, decoded)
            ref = z.fit.deployment(a)[1]
            n = len(qs) + len(z.t.b.d.source.repeats(len(qs)))
            costs.append(
                row(
                    c,
                    p,
                    a,
                    ref["parameters"],
                    ref["bytes"] + z.fit.head(a).stat().st_size,
                    *(f"{v:.2f}" for v in z.buffers(p, a)),
                    f"{rss:.1f}",
                    f"{1000 * seconds / n:.2f}",
                    f"{err:.2e}",
                )
            )
    return outputs, costs


def combined(views):
    result = {p: hits for p, (hits, _) in views.items()}
    if len(result) == 2:
        result[BOTH] = {
            u: result[data.INSIDE][u] & result[data.ACROSS][u] for u in UNITS
        }
    return result


def append(rows, flips, c, a, views, ref):
    for task in data.TASKS:

        def subset(s, task=task):
            return {k for k in s if k[0] == task}

        for p, scores in combined(views).items():
            own = subset(scores["answer"])
            teach = subset(ref[p]["answer"])
            kept = own & teach
            rows.append(
                row(
                    c,
                    a,
                    p,
                    task,
                    *(len(subset(scores[u])) for u in UNITS),
                    len(teach),
                    len(kept),
                    len(teach - kept),
                    len(subset(scores["sets"] & ref[p]["sets"])),
                )
            )
        if len(views) == 2:
            counts = changes(*(views[p][1] for p in data.PANELS), task)
            if counts[0] != len(subset(combined(views)[BOTH]["answer"])):
                raise ValueError("Paired correctness mismatch")
            flips.append(row(c, a, task, *counts))


def report():
    if not data.READY.exists():
        return []
    n = len(data.checked())
    out = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"Sealed {n:,} prompts with both students fixed. Inside keeps both values and the effective threshold in one decade. Across adds five to the two values and the threshold or removal, leaving every answer unchanged while reversing the cue from the last digit. No answers or synthetic features enter the decoder.",
        "",
    ]
    if not data.DEST.exists():
        return out
    ref = teacher()
    scores = combined(ref)
    rows, flips, costs = [], [], []
    append(rows, flips, "120B", "direct", ref, scores)
    for c in fit.CUTS:
        models, usage = gather(c)
        costs.extend(usage)
        for a, views in models.items():
            append(rows, flips, c, a, views, scores)
    return [
        *out,
        "Each task includes 768 replies. Amount and Boundary require both sides correct in 192 pairs where changing the requested amount or the cutoff changes the answer. Stable covers 384 changes to these same inputs that preserve the answer. Other counts 384 changes to the irrelevant record. Sets require all eight combinations out of 96 sets. Both requires success on both numerical ranges. Teacher, Kept and Missed count individual teacher successes. Shared sets count teacher sets the student also solves.",
        "",
        *table(
            "Cut/Edit/Panel/Task/Right/Amount/Boundary/Stable/Other/Sets/Teacher/Kept/Missed/Shared sets",
            rows,
            4,
        ),
        "Per task, the 768 matched shifts divide into always correct, always wrong, changed in the direction of the last digit cue, changed against it and incomplete. The cue predicts high when the requested record ends above five. Following it can suggest a shortcut without establishing how the calculation is implemented.",
        "",
        *table("Cut/Edit/Task/Right/Wrong/Cue/Opposite/Incomplete", flips, 3),
        *(
            [
                "Only panels with matching rollback and verified signal identities are included. Parameters count the model and adapter. Bytes include the comparison. Memory in MiB and traced latency in milliseconds per input including repetitions.",
                "",
                *table(
                    "Cut/Panel/Edit/Parameters/Bytes/KV/Device/Buffers/RSS/ms/Error",
                    costs,
                    3,
                ),
            ]
            if costs
            else []
        ),
    ]
