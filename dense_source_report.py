"""Aggregate the fit, reloaded action checks and autonomous decisions by placement."""

from statistics import fmean

import dense_fork_sort_report as prior
import dense_source_trial as trial
from dense_rule_fork_report import interval
from followups import row
from width_study import read

t, pack, m, broad = trial.t, trial.pack, trial.m, prior.broad
TITLE = "### Can moving width between two layers recover tool decisions?"
N = m.cases.HALF


def signals(inputs, rows):
    by_topic = list(map(fmean, m.losses(inputs, rows)))
    correct = [y == pred for (_, y), (pred, _) in zip(inputs, rows, strict=True)]
    return (
        by_topic,
        sum(correct),
        sum(all(correct[j : j + 4]) for j in range(0, len(rows), 4)),
    )


def fitting(inputs, base, plans, records):
    scores = {k: m.cost(inputs, rows) for k, rows in records.items()}
    contexts = {
        k: [fmean(c) for c in zip(*m.losses(inputs, rows), strict=True)]
        for k, rows in records.items()
    }
    ref = scores[m.mask(base)]
    improvements = protected = 0
    rows = []
    joint = []
    for pair in m.swaps(base):
        layers = m.apply(base, pair)
        score = scores[m.mask(layers)]
        deltas = [
            x - y
            for x, y in zip(
                contexts[m.mask(layers)], contexts[m.mask(base)], strict=True
            )
        ]
        if max(deltas[:2]) < 0:
            improvements += 1
            protected += max(deltas[2:]) <= 0
        included = pair[0] not in plans[m.TWO] and pair[1] in plans[m.TWO]
        if included:
            joint.append(score - ref)
        files = [arm for arm in (m.WIN, m.LOW) if layers == plans[arm]]
        if included:
            files.append(m.TWO)
        rows.append(
            row(
                *pair,
                f"{score:.4f}",
                f"{score - ref:+.4f}",
                *(f"{delta:+.4f}" for delta in deltas),
                ", ".join(files) or "–",
            )
        )
    if len(joint) != 2:
        raise ValueError("Missing component exchange")
    return [
        f"The original Contrast fit cost was {ref:.4f}. Each row narrows one layer and restores full width to another within the same group. Negative changes improve the mean negative log probability of the intended first token. The two individual changes predict a combined cost of {ref + sum(joint):.4f} if they add.",
        "",
        f"In a retrospective check of the fitting prompts, {improvements} exchanges lowered loss for both missing and irrelevant cards. Of these, {protected} also avoided any increase in either the web or verdict context. The last four numerical columns give changes by context. All scores here use simulated gates and the first token only.",
        "",
        "| Narrow | Restore | Fit cost | Change | Missing | Irrelevant | Web | Verdict | Selected for |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]


def probes(inputs, results):
    rows, details = [], []
    for kind in ("gated", "physical"):
        files = results[kind]
        ref = signals(inputs[N:], files[pack.BASE][N:])[0]
        for name, records in files.items():
            check, correct, complete = signals(inputs[N:], records[N:])
            change = [x - y for x, y in zip(check, ref, strict=True)]
            diff = sum(
                p[0] != g[0]
                for p, g in zip(
                    results["physical"][name], results["gated"][name], strict=True
                )
            )
            rows.append(
                row(
                    kind,
                    name,
                    f"{m.cost(inputs[:N], records[:N]):.4f}",
                    f"{fmean(check):.4f}",
                    *interval(change),
                    correct,
                    complete,
                    diff if kind == "physical" else "–",
                )
            )
    for name, records in [("Dual", results["parent"]), *results["physical"].items()]:
        costs = m.losses(inputs[N:], records[N:])
        _, correct, complete = signals(inputs[N:], records[N:])
        details.append(
            row(
                name,
                *(f"{fmean(x):.4f}" for x in zip(*costs, strict=True)),
                correct,
                complete,
            )
        )
    return [
        "The fit and check partitions have 12 disjoint exhibit names each. A quartet contains no card, two wrong cards and a matching card, with the observation either supplied throughout or absent throughout. One token changes between the three cards. Count a quartet only if all four first tokens are correct. FACT and WEB each need a second token to finish the word.",
        "",
        "Compare each check cost with Contrast in the same implementation. Intervals resample the 12 paired check exhibits 2,000 times. The last column counts where the reloaded file chose a different first token than the corresponding gate intervention across both splits. The baseline repeated after reversal and after reopening the file.",
        "",
        "| Implementation | File | Fit cost | Check cost | Change | 95% interval | Correct /96 | Quartets /24 | Differences /192 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|",
        *rows,
        "",
        "Each of four contexts has equal weight. These are check costs by context from physical files, including the wide reference.",
        "",
        "| File | Missing card | Irrelevant card | Need web | Can answer | Correct /96 | Quartets /24 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]


def preference(inputs, records, supplied):
    """Return the FACT log odds on wrong and right cards for each exhibit."""
    if not inputs or len(inputs) % 8 or len(records) != len(inputs):
        raise ValueError("Incomplete card groups")
    output = []
    for i in range(4 if supplied else 0, len(inputs), 8):
        alt = m.cases.TOKENS.index(inputs[i + 3][1])
        if alt not in ((2, 3) if supplied else (1,)):
            raise ValueError("Wrong alternative")
        scores = [loss[alt] - loss[0] for _, loss in records[i + 1 : i + 4]]
        wrong, right = fmean(scores[:2]), scores[-1]
        output.append((wrong, right, wrong - right, (wrong + right) / 2))
    return output


def sensitivity(inputs, results):
    rows = []
    for supplied in (False, True):
        ref = preference(inputs[N:], results["physical"][pack.BASE][N:], supplied)
        for arm, records in [("Dual", results["parent"]), *results["physical"].items()]:
            values = preference(inputs[N:], records[N:], supplied)
            shifts = [
                interval([a[k] - b[k] for a, b in zip(values, ref, strict=True)])
                for k in (2, 3)
            ]
            rows.append(
                row(
                    arm,
                    "Supplied" if supplied else "Absent",
                    *(f"{fmean(col):+.4f}" for col in zip(*values, strict=True)),
                    *shifts[0],
                    *shifts[1],
                )
            )
    return [
        "A retrospective test separates a general preference for the fact database from sensitivity to the card name. On the 12 check exhibits subtract the log probability of the correct alternative from that of FACT, using the first token of each. The alternative is WEB without an observation and the correct verdict with it. A positive value favors FACT. Average the two wrong cards within each exhibit. Exclude prompts with no card.",
        "",
        "Sensitivity is the wrong-card preference minus the right-card preference. The midpoint is their mean. Adding the same bias to both preferences moves the midpoint and leaves sensitivity unchanged. Changes compare each physical file with Contrast. Intervals resample paired exhibits 2,000 times.",
        "",
        "| File | Observation | Wrong card | Right card | Sensitivity | Midpoint | Sensitivity change | 95% interval | Midpoint change | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
        *rows,
        "",
    ]


def recovery(wide, before, teacher, labels, after):
    lost = (wide & teacher) - before
    web = {k for k in lost if labels[k] == "web before facts"}
    return [
        len(lost),
        len(lost & after),
        len(web),
        len(web & after),
        len((before & teacher) - after),
    ]


def stages(keys, decisions):
    first = [decisions[k] for k in keys if decisions[k]["first"]]
    enough = [a for a in first if a["sufficient"]]
    solved = sum(a["minimal"] for a in enough)
    if solved != sum(decisions[k]["minimal"] for k in keys):
        raise ValueError("Inconsistent decision stages")
    return [len(keys), len(first), len(enough), solved]


def tools(teachers):
    available = [arm for arm in trial.ORDER if trial.marker(arm, trial.TOOLS).exists()]
    if not available:
        return ["The complete catalog trials are pending.", ""]
    golds = teachers()
    before = t.tools(pack.BASE)
    original = read(trial.base(trial.TOOLS))
    labels, _ = prior.decision_audit(original, before)
    wide = t.h.BASE.checked(t.h.BASE.key(t.s.WIDE, t.b.DUAL), t.TOOLS)
    teacher = golds[1]["search"]
    previous = before["search"] & teacher
    lost = (wide["search"] & teacher) - previous
    web = {k for k in lost if labels[k] == "web before facts"}
    rows, effects, paths = [], [], []
    for arm in (pack.BASE, *available):
        doc, hits = (
            (original, before)
            if arm == pack.BASE
            else (read(trial.marker(arm, trial.TOOLS)), trial.tools(arm))
        )
        changed = broad.different(
            t.v.t.replay(original, "direct"), t.v.t.replay(doc, "direct")
        )
        _, decisions = prior.decision_audit(doc, hits)
        for group, keys in (
            ("Web first", web),
            ("Contrast successes", previous),
            ("All teacher searches", teacher),
        ):
            paths.append(row(arm, group, *stages(keys, decisions)))
        effects.append(
            row(
                arm,
                *recovery(
                    wide["search"],
                    before["search"],
                    golds[1]["search"],
                    labels,
                    hits["search"],
                ),
                changed,
                f"{sum(doc['data']['buffers'].values()):,.2f}",
                f"{sum(doc['data'][k]['seconds'] for k in ('first', 'second')):.2f}",
            )
        )
        for budget, gold in zip((24, 768), golds, strict=True):
            for task, results in hits.items():
                rows.append(
                    row(
                        arm,
                        f"{task} · {budget}",
                        *broad.earlier.overlap(gold[task], before[task], results),
                    )
                )
    return [
        "Full searches require the right calls, keys and grounded verdicts in two fixed offline catalogs. Recoveries count specific successes shared by Dual and the 768-token teacher that Contrast lost. The web-first subset incorrectly started with the web tool instead of the fact database. New losses count teacher successes held by Contrast. Changed counts any altered path among 240 searches and supplied readings. Time covers both catalogs. Reset reopens Contrast.",
        "",
        "| File | Prior losses | Recovered | Web first | Recovered web first | New losses | Changed | Buffers MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        "As a follow-up, trace the same searches through three nested stages. The first action needs the right source and key. Sufficient evidence requires all necessary calls after a correct start. Solved also requires a grounded correct verdict with a minimal sequence. The groups overlap.",
        "",
        "| File | Original group | Cases | Correct start | Sufficient evidence | Solved |",
        "|---|---|---:|---:|---:|---:|",
        *paths,
        "",
        "Every student has 24 tokens per action. The task suffix gives the teacher budget. Compare gained and lost teacher successes against Contrast.",
        "",
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def panel():
    available = [arm for arm in trial.ORDER if trial.marker(arm, trial.BROAD).exists()]
    if not available:
        return ["The independent reasoning and game trials are pending.", ""]
    study = t.h.f.dataset()
    gold = t.h.f.teacher(study)
    rows, costs = [], []
    for arm in (pack.BASE, *available):
        _, runs, records = (
            t.checked(arm, study) if arm == pack.BASE else trial.checked(arm, study)
        )
        hits, diff, games = broad.stable(runs, records, study[0][0])
        if arm == pack.BASE:
            reference = hits
        for task, target in gold.items():
            rows.append(
                row(
                    arm,
                    task,
                    *broad.earlier.overlap(target, reference[task], hits[task]),
                )
            )
        for order in t.p.ORDERS:
            costs.append(
                row(arm, order, diff, games, *broad.r.parallel.cost(records[order]))
            )
    return [
        "Compare complete pairs and games with Contrast. Changed paths between request orders lose credit. The time and token counts cover 224 questions and 24 games per order.",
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
    if not m.FIT.exists():
        return []
    plans, records = m.frozen()
    inputs = m.cases.checked()
    base = m.pack.checked()[pack.BASE]["layers"]
    lines = [
        TITLE,
        "",
        "The [exchange protocol](ACTIVATIONS.md#can-moving-a-single-wide-layer-restore-the-decision-to-look-up-a-missing-card) tests 20 choices on new artificial cards. Best minimizes the fitting cost. Control maximizes it among exchanges that narrow the same layer. Two combines the two best changes that narrow different layers. Each placement retains six wide layers. The names differ from those in the scored catalogs, while the template and underlying observations recur.",
        "",
        *fitting(inputs[:N], base, plans, records),
    ]
    if pack.TEST.exists():
        info = pack.exported()[pack.BASE]
        audit = pack.audited()
        lines.extend(
            [
                f"All four compact deployments contain {info['parameters']:,} parameters and occupy {info['bytes']:,} bytes each including the adapter.",
                "",
                *probes(inputs, audit),
                *sensitivity(inputs, audit),
            ]
        )
    return [*lines, *tools(teachers), *panel()]
