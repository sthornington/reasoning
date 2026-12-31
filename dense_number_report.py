"""Behavioral transfer of numerical layer choices on verified exports."""

from collections import Counter
from statistics import fmean

import dense_card_numbers_report as probe
import dense_card_report as card
import dense_number_history_report as history
from followups import row

panel, e, u = card.panel, card.n, card.u
actions = panel.numeric
p, n = actions.pack, actions.n
TITLE = "### Does a stronger numerical comparison survive export and autonomous lookup?"


def kind(value, threshold):
    if value == threshold:
        return "tie"
    if int(value) != int(threshold):
        return "whole"
    return "above" if value > threshold else "below"


def audit(hits, rec):
    answers = {}
    catalog = e.read(e.g.h.x.h.SNAPSHOT)
    for suffix, bench, trials in zip(
        ("A", "B"), (e.g.t.task, e.g), e.v.replay(rec, "direct"), strict=True
    ):
        for q, trial in zip(bench.panel(), trials, strict=True):
            if trial["uid"] != q["uid"]:
                raise ValueError("Mismatched evidence")
            if q["need"] == "read":
                continue
            _, v = card.finish_kind(q, trial["actions"], catalog, bench.book)
            if v is not None:
                group = kind(catalog[q["month"]]["magnitude"], q["threshold"])
                key = ("Search " + suffix, (q["name"], q["condition"], q["above"]))
                answers[key] = group, v
    ok = card.pairs(hits["search"])
    counts = {k: Counter() for k in ("above", "below", "whole", "tie")}
    for label, who, cond in card.pairs(answers):
        group, a = answers[label, (who, cond, True)]
        other, b = answers[label, (who, cond, False)]
        win = (label, who, cond) in ok
        if group != other or (win and a == b):
            raise ValueError("Inconsistent pairing")
        counts[group]["pass" if win else "wrong" if a != b else a] += 1
    if sum(c["pass"] for c in counts.values()) != len(ok):
        raise ValueError("Missing pair")
    return counts


def boundaries(labels):
    rows = []
    for (arm, _), (hits, rec) in labels.items():
        counts = audit(hits, rec)
        rows.append(
            row(
                arm,
                *(f"{v['pass']}/{v.total()}" for v in counts.values()),
                counts["tie"]["YES"],
            )
        )
    return [
        "This exploratory split keeps pairs with both exact call sequences and both correct citations. Above and below compare tenths with the same integer. Whole means that the integer parts differ. The denominator is specific to each model. Months and names repeat across conditions. Every tie here is at 7.2. These fractions cannot isolate an effect of equality by themselves.",
        "",
        "| Physical file | Above | Below | Whole | Tie | YES twice on ties |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def physical():
    if not p.FILES.exists():
        return []
    info = p.checked()
    lines = [
        "The three rules use only the first half of the numerical histories. Owner identifies the physical placement. A repeated owner carries no independent evidence. Bytes include the adapter.",
        "",
        "| Rule | Owner | Wide layers | Parameters | Bytes |",
        "|---|---|---|---:|---:|",
        *(
            row(
                k,
                rec["owner"],
                ", ".join(map(str, rec["layers"])),
                f"{rec['parameters']:,}",
                f"{rec['bytes']:,}",
            )
            for k, rec in info.items()
        ),
        "",
    ]
    if not p.TEST.exists():
        return lines
    xs = n.inputs()[n.N :]
    rows = {k: v[n.N :] for k, v in p.replay().items()}
    gates = n.checked(True)[1]
    keys = {u.D: 0, u.C: n.m.mask(n.d.base_layers()), **n.selected()}
    changes = []
    profiles = {}
    for arm in p.ORDER:
        real = rows[arm]
        sim = gates[keys[arm]][n.N :]
        profiles[arm] = n.metrics(xs, real)
        deltas = n.d.delta(profiles[arm], n.metrics(xs, sim))
        changes.append(
            row(
                arm,
                sum(x[0] != y[0] for x, y in zip(real, sim, strict=True)),
                *(f"{fmean(d[i] for d in deltas):+.4f}" for i in range(3)),
                sum(d[4] for d in deltas),
            )
        )
    comparisons = []
    for a, b in (
        (n.SIGN, n.LOW),
        (n.SIGN, u.UNION),
        (n.WORST, u.UNION),
        (n.WORST, n.LOW),
    ):
        values = n.d.delta(profiles[a], profiles[b])
        contrasts = [
            fmean([x[0], y[0]]) for x, y in zip(values[::2], values[1::2], strict=True)
        ]
        comparisons.append(
            row(
                a,
                b,
                *card.r.interval(contrasts),
                sum(q[4] > 0 for q in values),
                sum(q[4] < 0 for q in values),
            )
        )
    return [
        *lines,
        "Reopened physical files, with no gates or adaptive selection at inference",
        "",
        *probe.describe(xs, rows, {k: k for k in p.ORDER}),
        "Physical minus simulated measurements use both kinds of number change together. Changed counts any first-token disagreement across the entire vocabulary. Dual was reopened at both ends and must match the original wide execution exactly.",
        "",
        "| File | Changed /96 | Contrast change | Worst loss change | Bias change | Quartet change |",
        "|---|---:|---:|---:|---:|---:|",
        *changes,
        "",
        "For each of 12 check exhibits average the two contrast changes, then resample exhibits 2,000 times. Turnover counts individual quartets.",
        "",
        "| First | Second | Contrast change | 95% interval | Quartets gained | Quartets lost |",
        "|---|---|---:|---|---:|---:|",
        *comparisons,
        "",
    ]


def pair_turnover(labels, golds):
    groups = [
        {("Search " + tag, q["name"]) for q in bench.panel()}
        for tag, bench in (("A", e.g.t.task), ("B", e.g))
    ]
    hits = {k: card.pairs(h["search"]) for (k, _), (h, _) in labels.items()}
    rows = []
    for a in n.METHODS:
        for b in (u.UNION, n.LOW, u.D):
            if a == b or a not in hits or b not in hits:
                continue
            for budget, ref in zip((24, 768), golds, strict=True):
                target = card.pairs(ref["search"])
                after, before, gold = [
                    {(tag, (who, cond)) for tag, who, cond in values}
                    for values in (hits[a], hits[b], target)
                ]
                rows.append(
                    row(
                        a,
                        b,
                        budget,
                        len(after & gold),
                        len(before & gold),
                        *card.paired_changes(after, before, gold, groups),
                    )
                )
    return [
        "For each teacher budget keep opposite-question pairs solved by the teacher. Both student files must find their own evidence. Resample names within each catalog 2,000 times to estimate intervals for the net count.",
        "",
        "| First | Second | Budget | First kept | Second kept | Gained | Lost | Net | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def tools(teachers, year):
    methods = [k for k in n.METHODS if actions.marker(k, year).exists()]
    if year and not methods:
        return []
    refs = (u.D, u.UNION) if year else (u.D, u.C, *u.ARMS)
    labels = {}
    costs = []
    for arm in (*refs, *methods):
        if arm in refs:
            _, data, result = e.checked(arm, year=year)
            scores = result[e.STATIC]
        else:
            _, data, scores = actions.checked(arm, year=year)
        labels[arm, e.STATIC] = scores
        costs.append(card.cost(arm, e.STATIC, data))
    lines = [] if year else boundaries(labels)
    if not methods:
        return lines
    if year:
        season = e.v.search.season
        golds = [
            {
                key: rec[1]
                for key, rec in e.v.search.year.other.categories(
                    season.checked(role)[0]["teacher"]
                ).items()
            }
            for role in ("teacher", "teacher-work")
        ]
        lines.extend(
            [
                "Alternate year with two phrasings. Both paired search requires both questions under both phrasings. The alternate year permits an opposite-distractor shortcut.",
                "",
            ]
        )
    else:
        golds = teachers()
        lines.extend(pair_turnover(labels, golds))
        lines.extend(card.finishing(labels, golds))
    return [
        *lines,
        *card.schedules(labels, golds, year),
        "First-order batched generation includes prompt processing and excludes tool latency, loading and scoring. These allocations do not measure peak memory.",
        "",
        "| File | Buffers MiB | Host gates MiB | Switches | Switch ms | Seconds | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def broad(arms=panel.NUMERIC):
    ready = [k for k in arms if panel.marker(k).exists()]
    if not ready:
        return []
    t, r = card.t, card.r
    study = t.h.f.dataset()
    teacher = t.h.f.teacher(study)
    rows, costs = [], []
    for arm in (u.D, u.UNION, *ready):
        _, runs, records = (
            t.h.ref.checked(t.s.WIDE, t.b.DUAL, study)
            if arm == u.D
            else panel.checked(arm, study)
        )
        hits, diff, games = r.broad.stable(runs, records, study[0][0])
        if arm == u.D:
            before = hits
        for task, gold in teacher.items():
            rows.append(
                row(arm, task, *r.broad.earlier.overlap(gold, before[task], hits[task]))
            )
        for mode in t.p.ORDERS:
            costs.append(
                row(arm, mode, diff, games, *r.broad.r.parallel.cost(records[mode]))
            )
    return [
        "The separate reasoning and game panel compares with wide Dual within the teacher's successes. Unstable paths earn no credit. The reset run reopens wide Dual.",
        "",
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "| File | Order | Unstable pairs | Unstable games | Buffers MiB | Seconds | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report(teachers):
    if not all(e.marker(k).exists() for k in (u.D, u.C, *u.ARMS)):
        return []
    return [
        TITLE,
        "",
        "The [physical comparison](ACTIVATIONS.md#does-a-rule-learned-from-numerical-comparisons-preserve-autonomous-judgment) freezes the selected layers before autonomous generation. The diagnostic below uses familiar development panels.",
        "",
        *physical(),
        *tools(teachers, False),
        *tools(teachers, True),
        *broad(),
        *history.report(),
    ]
