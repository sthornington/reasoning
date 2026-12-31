"""Aggregate full two-evidence decisions and teacher-overlap counts only."""

import random
from collections import Counter

import dense_boundary_trial as b
from followups import row

TITLE = "### Does the student use the relevant record at and around a tie?"
STRATA = {"Tie": (0,), "Tenths": (-1, 1), "Whole": (-10, 10), "All": b.cases.STEPS}


def flip_direction(responses):
    scores = {}
    for q, answer in zip(b.cases.cases(), responses, strict=True):
        key = q["identity"], q["step"], q["above"], q["side"]
        scores[key] = b.cases.score(q, answer, 768)
    result = {}
    for step in b.cases.STEPS:
        for above in (True, False):
            counts = Counter()
            for i in range(12):
                lo, hi = (scores[i, step, above, s] for s in b.cases.SIDES)
                if not (lo[1] and hi[1]):
                    counts["missing"] += 1
                elif lo[0] == hi[0]:
                    counts["right" if lo[2] else "wrong"] += 1
                elif (hi[0] == "YES") == above:
                    counts["follows"] += 1
                else:
                    counts["opposes"] += 1
            result[step, above] = counts
    return result


def subset(keys, steps):
    return {k for k in keys if k[1] in steps}


def paired(a, z, target):
    gained = (a - z) & target
    lost = (z - a) & target
    group = Counter(i for i, q in gained)
    group.subtract(i for i, q in lost)
    if set(group) - set(range(12)):
        raise ValueError("Wrong cluster")
    values = [group[i] for i in range(12)]
    rng = random.Random(3328331)
    scores = sorted(sum(rng.choices(values, k=12)) for _ in range(2000))
    return [
        len(gained),
        len(lost),
        len(gained) - len(lost),
        f"{scores[49]:+} to {scores[1949]:+}",
    ]


def describe(all_hits):
    rows, overlap, contrasts = [], [], []
    refs = [f"Teacher {j}" for j in b.BUDGETS]
    for arm, hits in all_hits.items():
        for label, steps in STRATA.items():

            def total(k, steps=steps, hits=hits):
                return len(subset(hits[k], steps))

            complete = total("groups")
            rows.append(
                row(
                    arm,
                    label,
                    48 * len(steps),
                    total("grounded"),
                    total("solved"),
                    total("answered"),
                    total("flips"),
                    12 * len(steps),
                    complete,
                )
            )
            if arm in refs:
                continue
            for ref in refs:
                if ref not in all_hits:
                    continue
                gold = subset(all_hits[ref]["groups"], steps)
                after = subset(hits["groups"], steps)
                kept = len(after & gold)
                overlap.append(
                    row(
                        arm,
                        ref,
                        label,
                        len(gold),
                        kept,
                        len(gold) - kept,
                        len(after - gold),
                    )
                )
    for first, second in (
        (b.u.UNION, b.u.D),
        (b.n.WORST, b.u.UNION),
        (b.n.SIGN, b.u.UNION),
        (b.n.WORST, b.n.LOW),
    ):
        if first not in all_hits or second not in all_hits:
            continue
        for label, steps in STRATA.items():
            for reference in ("All", *refs):
                if reference == "All":
                    target = {(i, d) for i in range(12) for d in steps}
                elif reference in all_hits:
                    target = subset(all_hits[reference]["groups"], steps)
                else:
                    continue
                contrasts.append(
                    row(
                        first,
                        second,
                        label,
                        reference,
                        len(target),
                        *paired(
                            all_hits[first]["groups"],
                            all_hits[second]["groups"],
                            target,
                        ),
                    )
                )
    lines = [
        "Cited requires the right card and value. Correct also requires the verdict. Answered twice counts matched changes to an irrelevant record with two parsed verdicts. Flips count changed verdicts in those pairs regardless of citation quality. A group passes only with four fully correct responses covering both question directions and both irrelevant measurements. Each file faces the same questions.",
        "",
        "| File | Change | Questions | Cited | Correct | Answered twice | Flips | Groups | Passed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if overlap:
        lines.extend(
            [
                "Compare each student with each teacher budget separately on groups of four. Extra counts groups the student alone completed.",
                "",
                "| Student | Reference | Change | Teacher groups | Kept | Missing | Extra |",
                "|---|---|---|---:|---:|---:|---:|",
                *overlap,
                "",
            ]
        )
    if contrasts:
        lines.extend(
            [
                "Gains and losses in complete groups for the first file versus the second, either on all groups or on a teacher's successes. The intervals resample 12 exhibit names 2,000 times with all changes to one name kept together.",
                "",
                "| First | Second | Change | Reference | Groups | Gained | Lost | Net | 95% interval |",
                "|---|---|---|---|---:|---:|---:|---:|---|",
                *contrasts,
                "",
            ]
        )
    return lines


def report():
    if not b.cases.READY.exists():
        return []
    b.cases.checked()
    lines = [
        TITLE,
        "",
        "The [boundary study](ACTIVATIONS.md#can-an-exported-student-handle-equality-and-ignore-an-unrelated-record) uses 12 new names and 240 supplied histories. The original tokenizer confirmed that each relevant change from equality and each irrelevant change edits exactly one token. No lookup is needed. The file labeled reopen repeats Dual. A budget of 24 tokens applies to students. Each must reproduce every response and its length in reverse request order.",
        "",
    ]
    costs = []
    contrasts = []
    all_hits = {}
    for arm in (b.TEACHER, *b.ORDER):
        if not b.marker(arm).exists():
            continue
        cfg, data, hits = b.checked(arm)
        for order, scores in hits.items():
            if arm != b.TEACHER and order != b.e.ORDERS[0]:
                continue
            label = arm if arm != b.TEACHER else "Teacher " + order
            all_hits[label] = scores
            run = data["trials"][order]
            for (step, above), counts in flip_direction(run["rows"]).items():
                contrasts.append(
                    row(
                        label,
                        f"{step / 10:+.1f}",
                        "at least" if above else "less than",
                        *(
                            counts[k]
                            for k in ("right", "wrong", "follows", "opposes", "missing")
                        ),
                    )
                )
            costs.append(
                row(
                    label,
                    cfg.get("owner", "–"),
                    f"{sum(data['buffers'].values()):,.2f}"
                    if arm != b.TEACHER
                    else "–",
                    f"{run['seconds']:.2f}",
                    run["tokens"],
                )
            )
    if not costs:
        return lines
    return [
        *lines,
        *describe(all_hits),
        "Exploratory breakdown after observing the wide student. Hold the actual value and threshold fixed. Step is the actual value minus the threshold. Raise the unrelated value from two tenths below to two tenths above the threshold. Follows means the verdict changes as if the unrelated value were the target. Opposes means it changes in the opposite direction. Only pairs with correct citations twice are classified. Each row covers 12 names.",
        "",
        "| File | Step | Relation | Both correct | Both wrong | Follows | Opposes | Missing citation or answer |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
        *contrasts,
        "",
        "First-order batched generation time includes prompt processing and excludes loading. The teacher and students use different engines and batch sizes. Compare times within the same engine. Buffers are allocated amounts, not peak memory.",
        "",
        "| File | Physical owner | Buffers MiB | Seconds | Generated tokens |",
        "|---|---|---:|---:|---:|",
        *costs,
        "",
    ]
