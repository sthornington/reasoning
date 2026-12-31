"""Report each completed stage after reloading the original physical cut."""

from collections import Counter
from statistics import mean

import dense_compare_cuts as q
import dense_compare_report as r
from dense_channel_report import table
from followups import row

START = "**Does comparison calibration survive feed-forward cuts?**"


def report():
    metrics, tests, changes, costs, tools = [], [], [], [], []
    competition = []
    for k in q.CUTS:
        t = q.stage(k)
        c = t.c
        if not c.marker(c.RESET).is_file():
            continue
        c.checked(c.RESET, verify=True)
        fits = t.fit.checked(verify=True)
        baseline = c.checked(q.BASE, verify=True)["rows"]
        keys = [p[0] for p in t.s.cases()[1][t.s.N :]]
        for m in q.STEPS[:-1]:
            info = c.identity(m)
            data = c.checked(m, verify=True)
            scores = data["rows"]
            held = scores[t.s.N : 2 * t.s.N]
            winners = Counter(c.trace.winner(x) for x in held)
            counts = [winners[v] for v in c.trace.x.TARGETS[4:]]
            restricted = sum(
                (x[4] > x[5]) == (key[1] == key[2]) and x[4] != x[5]
                for x, key in zip(held, keys, strict=True)
            )
            competition.append(
                row(
                    k,
                    m,
                    *counts,
                    len(held) - sum(counts),
                    f"{mean(max(x[4:6]) - x[9] for x in held):.4f}",
                    restricted,
                )
            )
            predicted = fits["effect"].get(m, [[0] * 4] * c.SIZE)
            errors = [
                abs(x[i + 4] - y[i + 4] - d[i])
                for x, y, d in zip(scores, baseline, predicted, strict=True)
                for i in range(4)
            ]
            metrics.append(
                row(
                    k,
                    m,
                    info["parameters"],
                    info["bytes"],
                    f"{max(errors):.5g}",
                    *r.stats(scores[t.s.N : 2 * t.s.N], keys),
                )
            )
        if not t.marker(c.RESET).is_file():
            continue
        t.checked(c.RESET)
        by = {}
        for m in q.STEPS[:-1]:
            values, doc = t.checked(m)
            for kind, (v, hits) in zip(t.KINDS, values, strict=True):
                tests.append(row(k, m, kind, *v))
                by[m, kind] = r.recall.actions(hits)
            costs.append(
                row(
                    k,
                    m,
                    "fresh",
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{doc['seconds']:.2f}",
                )
            )
        for m in c.MODES:
            refs = (q.BASE, "self") if m == "transfer" else (q.BASE,)
            for ref in refs:
                for kind in t.KINDS:
                    before, after = by[ref, kind], by[m, kind]
                    changes.append(
                        row(
                            k,
                            m,
                            ref,
                            kind,
                            len(before),
                            len(after),
                            len(before & after),
                            len(after - before),
                            len(before - after),
                        )
                    )
        if not t.marker(c.RESET, t.TOOLS).is_file():
            continue
        import dense_report

        t.tool_checked(c.RESET)
        gold = dict(dense_report.teacher()[1])
        base = t.tool_checked(q.BASE)[0]
        for m in q.STEPS[:-1]:
            hits, doc = t.tool_checked(m)
            for kind in ("search", "reading"):
                tools.append(
                    row(
                        k,
                        m,
                        kind,
                        len(gold[kind]),
                        len(hits[kind]),
                        *r.prior.retained(base[kind], hits[kind], gold[kind]),
                    )
                )
            d = doc["data"]
            costs.append(
                row(
                    k,
                    m,
                    "tools",
                    f"{sum(d['buffers'].values()):.2f}",
                    f"{sum(d[z]['seconds'] for z in ('first', 'second')):.2f}",
                )
            )
    if not metrics:
        return []
    lines = [
        START
        + " [Same procedure at three budgets](ACTIVATIONS.md#does-the-same-comparison-edit-survive-a-different-physical-cut). Each condition refits only the final gains. These are related models. The names and labels were used earlier. Native results on 96 check histories require an exact trace replay on rollback. Error is the maximum absolute prediction error over four action scores on all 256 initial histories.",
        "",
        *table(
            "File/Edit/Parameters/Bytes/Error/Mean/Measurement/Wording/Joint/YES/NO/Right/Opposite/Swapped/All",
            metrics,
            2,
        ),
        "Exploratory check after observing extra requests on Guided. Lead measures the better verdict score minus the strongest other token, averaged over the 96 questions. Restricted counts correct verdicts from comparing YES to NO alone, with ties counted wrong. The student is free to choose any token in the actual trials.",
        "",
        *table("File/Edit/YES/NO/FACT/WEB/Other/Lead/Restricted", competition, 2),
    ]
    if tests:
        lines += [
            "Decisions with both citations on 96 questions in each wording. The two pair counts are out of 48 and All is out of 24. Each file reproduced the original 192 replies on reload.",
            "",
            *table(
                "File/Edit/Form/Extra/Answers/Citations/Verdict/Correct/Opposite/Swapped/All",
                tests,
                3,
            ),
            "Changes on complete pairs with opposite questions.",
            "",
            *table(
                "File/Edit/Reference/Form/Before/After/Both/Gained/Lost", changes, 4
            ),
        ]
    if tools:
        lines += [
            "Autonomous decisions and supplied readings. Solved counts all successes. The last six columns compare teacher successes against each file's own unmodified version. Tool reload reproduced the original histories.",
            "",
            *table(
                "File/Edit/Task/Teacher/Solved/Before/After/Both/Gained/Lost/Neither",
                tools,
                3,
            ),
        ]
    if costs:
        lines += [
            "Server buffers and timed calls.",
            "",
            *table("File/Edit/Task/MiB/Seconds", costs, 3),
        ]
    return lines
