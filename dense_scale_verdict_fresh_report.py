"""Compare a second read and the unmodified decoder on new problems."""

import dense_scale_verdict_fresh as f
import dense_scale_verdict_report as base
from dense_channel_report import table
from followups import row

live, t, z = f.live, f.t, base.earlier
TITLE = "**Does the live rule travel across sizes?**"


def marker():
    return f.runner.marker(f.w.WRITE, f.c.RESET)


def compare(scores, groups, goal, method, other, label, ref):
    for k, skill in enumerate(base.SKILLS):
        a, b = scores[other][k], scores[method][k]
        v = z.grouped.describe(z.grouped.change(groups, a, b, goal[k]))
        yield row(label, ref, skill, len(b - a), len(a - b), *v[-3:])


def family_counts(scores, kindmap):
    return [sum(kindmap[a[0]] == k for a in scores[0]) for k in t.KINDS]


def teacher_marker():
    return f.study().teacher().marker(t.s.TEST)


def teacher_table(qs, ref):
    rows = []
    for label, kinds in [*((k, [k]) for k in t.KINDS), ("All", t.KINDS)]:
        scores = z.split(z.scoring.score(qs, ref["rows"], kinds)[1])
        rows.append(row(label, sum(q.kind in kinds for q in qs), *z.counts(scores)))
    return table("Family/Asked/Correct/Rule 1/Rule 2/Four/Twelve", rows, 1)


def reference():
    if not teacher_marker().is_file():
        return []
    qs = f.questions()
    ref = f.study().teacher().checked(t.s.TEST)
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-reconsideration-transfer-across-three-physical-sizes). The fresh 120B reference is complete. The three-size comparison awaits the student runs and restoration checks. Each underlying problem appears with two premises, two rules and three answer codes. Four requires both rules on both premises. Twelve requires all answer codes too.",
        "",
        *teacher_table(qs, ref),
    ]


def report():
    if not marker().is_file():
        return reference()
    f.checked(f.w.WRITE, f.c.RESET)
    f.study().student().checked(f.c.RESET, t.LONG)
    teacher = f.study().teacher().checked(t.s.TEST)
    qs = f.questions()
    kindmap = {q.group: q.kind for q in qs}
    groups = [
        sorted(g for g, val in kindmap.items() if val == kind) for kind in t.KINDS
    ]
    if list(map(len, groups)) != [8] * 4:
        raise ValueError("Missing problems")
    goal = z.split(z.scoring.score(qs, teacher["rows"], t.KINDS)[1])
    scores = {}
    results = [
        row("120B", "ordinary", *z.counts(goal), 0, *family_counts(goal, kindmap))
    ]
    resources = []
    changes = []
    independent = []
    gates = []
    for m in f.ARMS[:-1]:
        ref = f.deployment(m)[1]
        orig = f.study().student().checked(m, t.LONG)
        recheck = f.checked(f.w.WRITE, m)
        arms = {"ordinary": orig["rows"], **recheck["rows"]}
        current = {}
        for mode, answers in arms.items():
            split = z.split(z.scoring.score(qs, answers, t.KINDS)[1])
            current[mode] = scores[m, mode] = [
                x & g for x, g in zip(split, goal, strict=True)
            ]
            right = current[mode]
            independent.append(
                row(
                    m,
                    mode,
                    len(split[0]),
                    len(goal[0] - split[0]),
                    len(split[0] - goal[0]),
                    len(split[3]),
                    len(goal[3] - split[3]),
                    len(split[3] - goal[3]),
                )
            )
            results.append(
                row(
                    m,
                    mode,
                    *z.counts(right),
                    len(goal[0] - right[0]),
                    *family_counts(right, kindmap),
                )
            )
            sec = (
                orig["seconds"]
                if mode == "ordinary"
                else recheck["pre"] + recheck["post"][mode]
            )
            doc = orig if mode == "ordinary" else recheck
            resources.append(
                row(
                    m,
                    mode,
                    ref["parameters"],
                    ref["bytes"],
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{sec:.2f}",
                    *z.rate(answers),
                )
            )
        refs = ["ordinary", live.KEEP, live.NEIGHBOR]
        test = base.passes(current, live.DROP, refs) and all(
            x >= y
            for other in refs
            for x, y in zip(
                family_counts(current[live.DROP], kindmap),
                family_counts(current[other], kindmap),
                strict=True,
            )
        )
        gates.append(f"{m} {'passed' if test else 'failed'}.")
        for other in refs:
            changes.extend(compare(current, groups, goal, live.DROP, other, m, other))
        if m != t.REF:
            changes.extend(
                compare(
                    scores,
                    groups,
                    goal,
                    (m, live.DROP),
                    (t.REF, live.DROP),
                    m,
                    "padded drop",
                )
            )
    return [
        TITLE
        + " [Protocol](ACTIVATIONS.md#does-reconsideration-transfer-across-three-physical-sizes). On the new draw we count teacher successes retained. Missed counts teacher answers lost. Eight is the 2.63B Zero file. All runs had a 768-token allowance. Both Zero reloads restored the original decisions in their respective modes. "
        + " ".join(gates),
        "",
        "Independent scores for the 120B teacher by family.",
        "",
        *teacher_table(qs, teacher),
        *table(
            "File/Mode/Answers/Rule 1/Rule 2/Four/Twelve/Missed/Parcel/Inventory/Order/Route",
            results,
            2,
        ),
        "Independently correct answers and groups of four. Lost counts teacher successes the student missed. Added counts teacher misses the student solved. Neither measure offsets the other.",
        "",
        *table(
            "File/Mode/Correct/Lost/Added/Four/Lost four/Added four", independent, 2
        ),
        "Paired changes from each listed control to Drop. Ranges resample whole problems within family.",
        "",
        *table("File/Control/Measure/Gained/Lost/Net/Low/High", changes, 3),
        "Deployed weights, reported buffers, generation seconds, tokens and work limits. Rereads include their share of generation and a fresh request.",
        "",
        *table("File/Mode/Parameters/Bytes/MiB/Seconds/Tokens/Limits", resources, 2),
    ]
