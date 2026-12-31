"""Transfer of protections to other histories and free generation."""

import dense_switch_quiet_report as previous
import dense_switch_steps_trial as trial
from dense_channel_report import table
from followups import row

d, q = trial.d, trial.prior
c, x, y = q.c, previous.x, previous.y
START = "**Does protection depend on the stage of a search?**"


def report():
    if not d.READY.is_file():
        return []
    doc = d.checked(verify=True)
    t = trial.experiment()
    effects = []
    for m in d.MODES:
        ref = doc[m]["ref"]
        effects.append(
            row(
                m,
                len(d.ids(m)),
                ref["parameters"],
                ref["bytes"],
                *(f"{a:.5g}" for a in doc[m]["stats"]),
            )
        )
    lines = [
        START
        + " [Study](ACTIVATIONS.md#does-the-choice-of-tool-step-matter-for-protection). Added counts extra constraints in addition to the original 160. Length compares projection norms with the original. Change and Constraint measure maximum training deviations before FP16. Error measures relative product error on development inputs. Guard and Selected measure maximum absolute product on all protected states and on the new constraints respectively after conversion. Before and After measure root mean square product on 12 other names before and after a lookup.",
        "",
        *table(
            "File/Added/Parameters/Bytes/Length/Change/Constraint/Error/Guard/Selected/Before/After",
            effects,
            1,
        ),
    ]
    cases = []
    costs = []
    for which in (q.FIRST, q.SECOND):
        b = t.panel(which)
        if not b.marker(c.RESET).exists():
            continue
        stage = b.stage()
        stage.checked(c.RESET)
        qs = b.old.s.study()[x.s.TEST]
        scorer = y.w.metrics if which == q.FIRST else y.scorer()
        base = b.old.checked(c.BASE)
        for m in d.MODES:
            item = stage.checked(m)
            answers = item["rows"]
            data = scorer(qs, answers)
            costs.append(
                row(
                    m,
                    which,
                    sum(z[2] for z in answers),
                    f"{sum(item['buffers'].values()):.2f}",
                    f"{item['seconds']:.2f}",
                )
            )
            for k in (*b.old.s.KINDS, "all"):
                counts = data[k][0]
                right = [
                    (
                        u[3] and u[1].upper().strip() == r.answer,
                        w[3] and w[1].upper().strip() == r.answer,
                    )
                    for r, u, w in zip(qs, base["rows"], answers, strict=True)
                    if k == "all" or r.kind == k
                ]
                cases.append(
                    row(
                        m,
                        which,
                        k,
                        counts[0],
                        counts[1],
                        counts[3],
                        *counts[7:],
                        sum(v and not u for u, v in right),
                        sum(u and not v for u, v in right),
                    )
                )
    if cases:
        lines += [
            "Both letter assignments are required for Letters. Both adds word responses and Complete requires all twelve answers in the group. Gains and losses count individual replies relative to Eight. Rollback restored the original replies.",
            "",
            *table(
                "File/Panel/Family/Asked/Valid/Right/Letters/Both/Complete/Gained/Lost",
                cases,
                3,
            ),
            "Free generation costs without startup.",
            "",
            *table("File/Panel/Tokens/MiB/Seconds", costs, 2),
        ]
    b = t.panel(q.TOOLS)
    if b.marker(c.RESET, q.TOOLS).exists():
        import dense_report
        import dense_route_audit as audit

        reader = b.stage().t
        reader.tool_checked(c.RESET)
        gold = dense_report.teacher()[1]
        base = reader.tool_checked(c.BASE)[0]
        tools = []
        changes = []
        cohort = base["search"] & gold["search"]
        for m in d.MODES:
            scores, record = reader.tool_checked(m)
            info = record["data"]
            reasons = audit.stages(b.marker(m, q.TOOLS), scores)
            changes.append(row(m, *audit.counts(reasons, cohort)))
            for k in ("search", "reading"):
                tools.append(
                    row(
                        m,
                        k,
                        len(gold[k]),
                        len(scores[k]),
                        *y.w.earlier.retained(base[k], scores[k], gold[k]),
                        f"{sum(info['buffers'].values()):.2f}",
                        f"{sum(info[l]['seconds'] for l in ('first', 'second')):.2f}",
                    )
                )
        lines += [
            "Compare teacher successes retained with Eight and locate the first failed step on its 88 matching searches. Costs cover both tests. Rollback restored every trajectory.",
            "",
            *table(
                "File/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither/MiB/Seconds",
                tools,
                2,
            ),
            *table(
                "File/Source/Key/Answer/Format/Later/Extra/Invalid/Citation/Verdict/Success",
                changes,
                1,
            ),
        ]
    return lines
