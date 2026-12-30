"""Separate additional teacher work from the original equal-budget puzzle scores."""

import dense_alias_report as alias
import dense_alias_retry as retry
import dense_bridge_trial as bridge
from followups import row
from width_study import read


def combined(original, extra, questions):
    by_key = {r[0]: r for r in extra}
    if (
        len(by_key) != len(extra)
        or set(by_key) != {r[0] for r in original if not r[3]}
        or len(original) % 8
    ):
        raise ValueError("Retry must cover only and all unfinished replies")
    hits = [[], []]
    finished = [[], []]
    for i, (source, question) in enumerate(zip(original, questions, strict=True)):
        if source[0] != question[0]:
            raise ValueError("Different question order")
        answer = source if source[3] else by_key[source[0]]
        hits[i % 2].append(answer[3] and answer[1] == question[2])
        finished[i % 2].append(answer[3])
    return [
        (sum(h), sum(f), alias.audit.solved(h, 4), alias.audit.solved(f, 4))
        for h, f in zip(hits, finished, strict=True)
    ]


def report():
    if not retry.DONE.exists() or not bridge.marker(bridge.fit.BOTH).is_file():
        return []
    meta, cases = retry.inputs()
    extra = retry.verify(read(retry.DONE), meta, cases)
    orig = alias.d.checked(alias.d.TEACHER)
    results = combined(orig, extra, alias.d.s.checked())
    first, _ = alias.measure(alias.d.TEACHER)
    wide, _ = alias.measure(alias.trial.fit.BONUS)
    small, _ = alias.measure(bridge.fit.BOTH, bridge)
    cost = sum(v[2] for v in extra)
    elapsed = sum(v[4] for v in extra)
    base = sum(v[2] for v in orig)
    lines = [
        "### What if the teacher retries only when time runs out?",
        "",
        f"Retain every original finished answer, including errors. For each unfinished answer use the independent retry, even if wrong. This uses {cost:,} additional generated tokens on top of {base:,} in the original run. The extra generation took {elapsed:.1f} seconds excluding model startup. The results below use more compute and do not replace the 768-token comparison.",
        "",
        "Wide uses the 1.52 GB truth edit with the count adjustment. Compact uses the two corrections at 1.38 GB. Both students use the original 21 decisions without any retries. Kept and missed refer to teacher group wins after retry. Extra finished and unfinished split student-only group wins according to whether the teacher returned every answer. Both forms requires all eight answers in a group.",
        "",
        "| Form | Right | Finished | Teacher groups before | After | Student | Student groups | Kept | Missed | Extra finished | Extra unfinished |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    def group(v, j):
        return v[j]["groups"] if j < 2 else v[0]["groups"] & v[1]["groups"]

    for j, label in enumerate(("Letters", "Names", "Both forms")):
        old = group(first, j)
        if j < 2:
            right, done, teacher, complete = results[j]
        else:
            right, done = "—", "—"
            teacher = results[0][2] & results[1][2]
            complete = results[0][3] & results[1][3]
        if not old <= teacher <= complete:
            raise ValueError("Prior teacher win lost")
        for name, values in (("Wide", wide), ("Compact", small)):
            solved = group(values, j)
            lines.append(
                row(
                    label,
                    right,
                    done,
                    len(old),
                    len(teacher),
                    name,
                    len(solved),
                    len(teacher & solved),
                    len(teacher - solved),
                    len((solved - teacher) & complete),
                    len(solved - complete),
                )
            )
    return lines + [""]
