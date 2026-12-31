"""Compare fixed adapter exchanges against their original and wider counterparts."""

import dense_blend_draw_report as old
import dense_joint_trial as t
from followups import row
from width_study import read

j, d = t.j, t.d
START = "**Does the earlier reasoning adapter transfer through a narrower residual stream?**"


def differences(observed, teacher, base, wide):
    return [
        len(observed),
        len(teacher & observed),
        len(teacher - observed),
        len(observed - teacher),
        len(observed - base),
        len(base - observed),
        len(observed - wide),
        len(wide - observed),
    ]


def retained(before, after, teacher):
    return [
        len(before & teacher),
        len(after & teacher),
        len(before & after & teacher),
        len((after - before) & teacher),
        len((before - after) & teacher),
        len(teacher - (after | before)),
    ]


def segment_rows(results, gold):
    changes = []
    for w in j.WIDTHS:
        current = results.get((w, j.JOINT), {})
        for m in (j.EARLY, j.LAST):
            candidate = results.get((w, m), {})
            for skill, teacher in gold.items():
                if skill in current and skill in candidate:
                    changes.append(
                        row(
                            w,
                            m,
                            skill,
                            *retained(current[skill], candidate[skill], teacher),
                        )
                    )
    if not changes:
        return []
    return [
        "Changes relative to Joint on teacher successes only. Early replaces the final input and output factors with those from the search adapter, including the change from rank 32 to four. Last instead replaces the earlier input factors. Both counts cases retained with and without the replacement. Gained and lost refer to the replacement relative to Joint. Neither counts teacher successes missed in both.",
        "",
        "| Width | Replacement | Skill | Joint | After | Both | Gained | Lost | Neither |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
    ]


def passed(gold, before, after, stable):
    return (
        stable
        and set(after) == set(before) == set(gold)
        and all(not before[k] - after[k] for k in before)
        and all(
            len(gold[k] & after[k]) > len(gold[k] & before[k])
            for k in ("draw 1", "draw 2")
        )
    )


def report():
    if not j.DONE.is_file():
        return []
    import dense_report

    data = j.checked()
    lines = [
        START
        + " [Follow-up after observing the original parent](ACTIVATIONS.md#is-the-search-adapter-already-costing-reasoning-before-narrowing). Parent and Drift use their frozen base weights. Early exchanges the input factors at the first fifteen sites. Last exchanges the final site, raising its rank from four to 32. Joint includes both. Restore reloads the original search adapter. The original wider Joint file and the projected original search adapter were both reproduced exactly.",
        "",
        "| Width | Edit | Parameters | Bytes |",
        "|---|---|---:|---:|",
        *(
            row(w, m, data[j.key(w, m)]["parameters"], data[j.key(w, m)]["bytes"])
            for w in j.WIDTHS
            for m in j.ARMS
        ),
        "",
    ]

    if not t.tool_marker(j.WIDE, j.JOINT).exists():
        return lines + ["Task results pending.", ""]
    gold = dict(dense_report.teacher()[1])
    results = {}
    stable = {}
    times = []
    for w in j.WIDTHS:
        module, key = t.ref(w)
        results[w, "original"] = module.stage().checked(key, t.TOOLS)
        for m in j.ARMS:
            file = t.tool_marker(w, m)
            if not file.is_file():
                continue
            results[w, m] = t.tool_checked(w, m)
            doc = read(file)["data"]
            seconds = sum(doc[k]["seconds"] for k in ("first", "second"))
            times.append(
                row(
                    w,
                    m,
                    "tools",
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{seconds:.2f}",
                    "—",
                    "—",
                )
            )
    if t.marker(j.WIDE, j.JOINT).exists():
        study = d.draw()
        bench = study.suite()
        inputs = bench.dataset()
        qs = inputs[0][0]
        draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
        gold.update(old.prior.earlier.split(bench.teacher(inputs), draws))
        for w in j.WIDTHS:
            for m in ("original", *j.ARMS[:-1]):
                if m == "original":
                    _cfg, runs, docs = study.runner().checked(d.KEY, w, inputs)
                elif t.marker(w, m).is_file():
                    _cfg, runs, docs = t.runner().checked(w, m, inputs)
                else:
                    continue
                scores, same, _ = old.audit.result(runs, docs, draws)
                stable[w, m] = same
                results[w, m].update(scores)
                for mode, doc in docs.items():
                    times.append(
                        row(
                            w,
                            m,
                            mode,
                            *old.prior.parallel.cost(doc),
                            "yes" if same else "no",
                        )
                    )
    outcomes = []
    verdict = []
    for (w, m), scores in results.items():
        original = results[w, "original"]
        wide = results[j.WIDE, m]
        for k, hits in scores.items():
            outcomes.append(
                row(w, m, k, *differences(hits, gold[k], original[k], wide[k]))
            )
        if m not in ("original", j.RESTORE) and (w, m) in stable:
            if (w, j.RESTORE) not in results:
                raise ValueError("Missing rollback")
            ok = passed(gold, original, scores, stable[w, m] and stable[w, "original"])
            verdict.append(w + " " + m + (" passed." if ok else " failed."))
    return [
        *lines,
        *segment_rows(results, gold),
        "Keep, Miss and Extra compare with the teacher. Original gains and losses use the search adapter on the same base. Wider gains and losses compare the same adapter combination at the two widths. Original results come from the earlier comparisons. The catalog and reasoning tasks have different budgets.",
        "",
        "| Width | Edit | Skill | Solved | Keep | Miss | Extra | Original gain | Original loss | Wider gain | Wider loss |",
        "|---|---|---|" + "---:|" * 8,
        *outcomes,
        "",
        "Tools records both catalogs. First and Mixed use the two orders of the 224 questions and 24 games. Buffer sums describe logged allocations. Time covers measured calls. Repeat requires the same results in both orders.",
        "",
        "| Width | Edit | Run | MiB | Seconds | Tokens | Repeat |",
        "|---|---|---|---:|---:|---:|---|",
        *times,
        "",
        "The exploratory test requires gains in teacher successes on both unaided draws, no original loss in any skill, order stability and exact search replay. "
        + (" ".join(verdict) if verdict else "Pending reasoning and rollback checks."),
        "",
    ]
