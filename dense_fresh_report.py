"""Compare six frozen files with the teacher on two new draws, counted once."""

import dense_fresh_trial as t
import dense_pair_outcomes as outcomes
import dense_parallel_report as parallel
import dense_request_order_report as earlier
from followups import row

f, b, p = t.f, t.b, t.p
SKILLS = ("unaided", "draw 1", "draw 2", *f.h.UNAIDED, "evidence", "games")
LIMITS = (96, 48, 48, *([16] * 7), 24)
TITLE = "### What transfers to two fresh draws with fixed inference?"


def comparisons(results, gold, stable):
    rows, decisions = [], []
    for k, arm in f.FILES:
        dest = (k, arm)
        if dest not in results:
            continue
        sources = []
        if arm == b.JOINT:
            sources.append(("Edit", (k, b.DUAL)))
        if k != b.K:
            sources.append(("Cut", (b.K, arm)))
        for kind, src in sources:
            if src not in results:
                continue
            improved = True
            protected = True
            for skill in SKILLS:
                before = results[src][skill]
                after = results[dest][skill]
                correct = gold[skill]
                gained = len((after - before) & correct)
                lost = len((before - after) & correct)
                if skill in ("draw 1", "draw 2") and gained <= lost:
                    improved = False
                if lost:
                    protected = False
                rows.append(
                    row(
                        kind,
                        k,
                        arm,
                        skill,
                        len(before & correct),
                        len(after & correct),
                        gained,
                        lost,
                    )
                )
            repeatable = stable[src] and stable[dest]
            passed = repeatable and protected and (kind == "Cut" or improved)
            decisions.append(
                row(
                    kind,
                    k,
                    arm,
                    *("yes" if x else "no" for x in (repeatable, protected)),
                    ("yes" if improved else "no") if kind == "Edit" else "–",
                    "pass" if passed else "fail",
                )
            )
    if not rows:
        return []
    return [
        "Edit compares Joint against Dual on the same layout. Cut compares a narrower layout against Parent with the same editing method. Only teacher successes enter these comparisons. Passing an edit requires a strict increase on both unaided draws. Both tests require stability and zero losses on any protected skill, evidence or games. A pass would establish retention relative to the starting student on this panel only.",
        "",
        "| Test | Layout | File | Stable | No losses | Both draws improved | Result |",
        "|---|---|---|---|---|---|---|",
        *decisions,
        "",
        "| Test | Layout | File | Skill | Before | After | Gained | Lost |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def answers(layout, arm, rows, teacher_rows):
    by_id = {r["uid"]: r for r in teacher_rows}
    if by_id.keys() != rows.keys():
        raise ValueError("Unmatched questions")
    result = []
    for domain in ("all", *f.h.UNAIDED, "evidence"):
        group = [
            i for i, key in by_id.items() if domain == "all" or key["domain"] == domain
        ]
        attempted = [by_id[i] for i in group if rows.get(i)]
        hits = sum(r["correct"] for r in attempted)
        unfinished = sum(not r["done"] for r in attempted)
        result.append(
            row(
                layout,
                arm,
                domain,
                len(group),
                len(attempted),
                hits,
                unfinished,
                len(attempted) - hits - unfinished,
            )
        )
    return result


def report():
    if not f.INPUTS.is_file():
        return []
    study = f.dataset()
    lines = [
        TITLE,
        "",
        "We [registered the comparison](ACTIVATIONS.md#does-the-stable-comparison-generalize-to-fresh-questions) before scoring. Each draw has 48 unaided pairs, eight supplied evidence pairs and 12 games. Neither half of a pair earns credit alone. We excluded earlier questions and used new game controls. The task families remain familiar. All six students have fixed weights, a 768-token allowance per turn and a reserved final answer. The 120B teacher controls its own stopping within 768 tokens. No teacher answers go to students. This panel does not test independent search.",
        "",
    ]
    if not f.TEACHER.is_file():
        return lines + [
            "All 224 questions and 24 games are locked. The teacher comparison is pending.",
            "",
        ]
    qs = study[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    gold = earlier.split(f.teacher(study), draws)
    lines.extend(
        [
            "| Skill | Trials | Teacher solved |",
            "|---|---:|---:|",
            *(
                row(key, n, len(gold[key]))
                for key, n in zip(SKILLS, LIMITS, strict=True)
            ),
            "",
        ]
    )
    teacher = f.read(f.TEACHER)
    rows = teacher["rows"]
    missed = [r for r in rows if not r["correct"]]
    time = sum(seconds for seconds, _ in teacher["calls"])
    tokens = sum(n for _, calls in teacher["calls"] for n, _ in calls)
    lines.extend(
        [
            f"On individual questions the teacher answered {len(rows) - len(missed)} of {len(rows)} correctly. Of the {len(missed)} misses, {sum(not r['done'] and r['length'] == 768 for r in missed)} reached the token limit without an answer, {sum(not r['done'] and r['length'] < 768 for r in missed)} stopped unfinished earlier and {sum(r['done'] for r in missed)} finished with an incorrect answer. Question and game generation took {time:,.2f} seconds for {tokens:,} tokens.",
            "",
            "| Skill | Incorrect completed answers | Unfinished answers |",
            "|---|---:|---:|",
            *(
                row(
                    kind,
                    sum(r["domain"] == kind and r["done"] for r in missed),
                    sum(r["domain"] == kind and not r["done"] for r in missed),
                )
                for kind in (*f.h.UNAIDED, "evidence")
            ),
            "",
        ]
    )
    checks, resources, performance, singles = [], [], [], []
    categories = []
    logic = []
    results, stable = {}, {}
    for k, arm in f.FILES:
        if not t.marker(k, arm).is_file():
            continue
        cfg, runs, records = t.checked(k, arm, study)
        categories.extend(outcomes.entries(k + " " + arm, gold, runs, qs, p.ORDERS))
        logic.append(outcomes.logic(k + " " + arm, gold, runs, qs, p.ORDERS))
        first, mixed = p.ORDERS
        singles.extend(
            answers(
                k,
                arm,
                {
                    uid: all(runs[m][1][uid][0]["correct"] for m in p.ORDERS)
                    for uid in runs[first][1]
                },
                rows,
            )
        )
        gaps = parallel.compare(runs[first], runs[mixed], records[mixed]["divergence"])
        checks.append(row(k, arm, gaps[0], *gaps[3:]))
        stable[k, arm] = not any((gaps[0], *gaps[3:]))
        count = (b.t.c.d.PARAMS if k == b.K else b.t.a.p.PARAMS) + b.t.t.fit.count(k)
        for mode in p.ORDERS:
            resources.append(
                row(
                    k,
                    arm,
                    mode,
                    f"{count:,}",
                    f"{cfg['bytes']:,}",
                    *parallel.cost(records[mode]),
                )
            )
        scores = earlier.split(
            {key: runs[first][0][key] & runs[mixed][0][key] for key in runs[first][0]},
            draws,
        )
        results[k, arm] = scores
        for key in SKILLS:
            a, z = gold[key], scores[key]
            performance.append(
                row(k, arm, key, len(z), len(a), len(z & a), len(a - z), len(z - a))
            )
    if not checks:
        return lines
    return [
        *lines,
        "Each student ran in the original and shuffled orders. Changes count different question token paths, normalized answers, full answer records and game records. Paths include all work tokens. Games compare recorded actions, final answers and outcomes.",
        "",
        "| Layout | File | Paths /224 | Answers /224 | Records /224 | Games /24 |",
        "|---|---|---:|---:|---:|---:|",
        *checks,
        "",
        "Count a student success once and only if it repeated in both orders. Kept and Missed partition the teacher successes. Extra counts student successes the teacher missed.",
        "",
        "| Layout | File | Skill | Solved | Teacher | Kept | Missed | Extra |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *performance,
        "",
        "Individual questions give a separate view. Partition student answers correct in both orders by whether the teacher answered correctly, stopped unfinished or gave a wrong answer. Answering an unfinished question says little about outreasoning a teacher that ran out of time.",
        "",
        "| Layout | File | Skill | Questions | Student correct | Both correct | Teacher unfinished | Teacher wrong |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *singles,
        "",
        *outcomes.table(categories),
        *outcomes.logic_table(logic),
        "",
        *comparisons(results, gold, stable),
        "Parameters and bytes include the adapter. Buffers are reported GPU allocations for weights, adapter, compute and cache. They exclude host allocations. Seconds measure generation calls including games and exclude model loading. Tokens exclude ignored padding.",
        "",
        "| Layout | File | Order | Parameters | Bytes | Buffers MiB | Seconds | Tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *resources,
        "",
    ]
