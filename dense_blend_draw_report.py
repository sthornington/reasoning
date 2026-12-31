"""Aggregate paired outcomes after sealing the qualifying shared basis files."""

import dense_blend_draw as d
import dense_value_draw_report as audit
from followups import row
from width_study import read

prior = audit.prior
START = "**Do the shared projections preserve fresh reasoning and play?**"


def compare(reference, baseline, candidate, stable):
    areas = ("unaided", "evidence", "games")
    return (
        stable
        and all(not baseline[s] - candidate[s] for s in areas)
        and all(
            len(reference[s] & candidate[s]) > len(reference[s] & baseline[s])
            for s in ("draw 1", "draw 2")
        )
    )


def report():
    if not d.SEAL.exists():
        return []
    study = d.draw()
    bench = study.suite()
    bench.seal()
    cohort = ", ".join(a for _, a in d.listed())
    lines = [
        START
        + " [Freeze the files that passed the search and reading comparison](ACTIVATIONS.md#does-the-shared-projection-transfer-to-new-reasoning-and-play). The registered group includes "
        + cohort
        + ". The parent and repair serve as references. Both student request orders must succeed. The 120B teacher has its own stopping rule within the same 768-token ceiling.",
        "",
    ]
    if not d.TEACHER.exists():
        return lines
    inputs = bench.dataset()
    qs = inputs[0][0]
    draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
    ref = prior.earlier.split(bench.teacher(inputs), draws)
    doc = read(d.TEACHER)
    seconds = sum(v for v, _ in doc["calls"])
    tokens = sum(n for _, batch in doc["calls"] for n, _ in batch)
    lines.extend(
        [
            f"The teacher generated {tokens:,} tokens in {seconds:.2f} seconds.",
            "",
            "| Skill | Cases | Teacher |",
            "|---|---:|---:|",
            *(
                row(s, n, len(ref[s]))
                for s, n in zip(audit.SKILLS, prior.LIMITS, strict=True)
            ),
            "",
        ]
    )
    tables, timing, outcomes, logic = [], [], [], []
    scores = {}
    for key, a in d.listed():
        if not d.marker(key, a).exists():
            continue
        cfg, runs, docs = study.runner().checked(key, a, inputs)
        new, stable, _ = audit.result(runs, docs, draws)
        scores[a] = (new, stable)
        outcomes.extend(prior.outcomes.entries(a, ref, runs, qs, d.f.p.ORDERS))
        logic.append(prior.outcomes.logic(a, ref, runs, qs, d.f.p.ORDERS))
        decision = "—"
        if a not in d.CONTROL:
            old, same = scores[d.REPAIR]
            decision = "yes" if compare(ref, old, new, stable and same) else "no"
        for s in audit.SKILLS:
            results = [
                a,
                s,
                len(new[s]),
                len(new[s] & ref[s]),
                len(ref[s] - new[s]),
                len(new[s] - ref[s]),
            ]
            for name in d.CONTROL:
                if name in scores and name != a:
                    other = scores[name][0][s]
                    results.extend((len(new[s] - other), len(other - new[s])))
                else:
                    results.extend(("—", "—"))
            tables.append(row(*results))
        timing.extend(
            row(
                a,
                mode,
                cfg["parameters"],
                cfg["bytes"],
                *prior.parallel.cost(record),
                "yes" if stable else "no",
                decision,
            )
            for mode, record in docs.items()
        )
    if not scores:
        return lines
    return [
        *lines,
        "Keep, Miss and Extra compare with teacher successes. Gain and Loss count all changes relative to the indicated smaller reference.",
        "",
        "| File | Skill | Solved | Keep | Miss | Extra | Parent gain | Parent loss | Repair gain | Repair loss |",
        "|---|---|" + "---:|" * 8,
        *tables,
        "",
        "Pass requires stable trajectories in both orders, no losses against the ordinary repair, and a strict increase in teacher successes retained on each draw. This is a comparison with the repair. Full conservation still requires zero teacher losses.",
        "",
        "| File | Order | Parameters | Bytes | MiB | Seconds | Tokens | Stable | Pass |",
        "|---|---|" + "---:|" * 5 + "---|---|",
        *timing,
        "",
        *prior.outcomes.table(outcomes),
        *prior.outcomes.logic_table(logic),
    ]
