"""Aggregate physical cuts chosen from independent paired work histories."""

from collections import Counter
from statistics import fmean

import dense_fork_trial as trial
import dense_turn_broad_report as broad
from followups import row
from width_study import read

m, pack, h, s = trial.rank, trial.pack, trial.h, trial.s
TITLE = "### Does protecting the layers that carry a changed instruction help after a physical cut?"


def selection(info):
    plans = info["plans"]
    a, b = info["halves"]
    rows = []
    for arm in m.MIXED:
        keep = plans[arm]
        rows.append(
            row(
                arm,
                ", ".join(map(str, keep)),
                *[f"{fmean(part['scores'][j] for j in keep):+.4f}" for part in (a, b)],
                *[sum(part["zero"][j] for j in keep) for part in (a, b)],
            )
        )
    return [
        f"The first 28 groups yielded {a['eligible']} of 56 usable pairs. The other 28 yielded {b['eligible']}. Shift measures the increase in the opposite token’s logit advantage, averaging groups and then layers equally. Changed counts altered choices after independently silencing each of six feed-forward branches at this position.",
        "",
        "| Selection | Kept wide | Fitting shift | Check shift | Fitting changed | Check changed |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def selection_check(info, data):
    """Rescore the frozen sets by group. Rank check groups only for diagnosis."""
    report = m.report
    groups = report.population(data, range(28, 56))[-1]
    shifts = [report.effect(data, groups, 2 * j + 1)[0] for j in range(26)]
    check = info["halves"][1]
    if (
        len(groups) != check["eligible"]
        or len(shifts[0]) != check["groups"]
        or [fmean(x) for x in shifts] != check["scores"]
    ):
        raise ValueError("Inconsistent check groups")
    plans = info["plans"]
    held = m.choose(check["scores"], check["zero"])
    grouped = list(zip(*shifts, strict=True))
    summaries = {
        arm: [fmean(x[k] for k in plans[arm]) for x in grouped] for arm in m.MIXED
    }
    differences = []
    for arm in m.MIXED[1:]:
        paired = [
            a - b for a, b in zip(summaries[m.STRONG], summaries[arm], strict=True)
        ]
        differences.append(row(arm, len(paired), *report.interval(paired)))
    stability = []
    for bucket in m.buckets():
        chosen = next(j for j in bucket if j in plans[m.STRONG])
        ranked = sorted(bucket, key=lambda j: -check["scores"][j])
        gap = check["scores"][ranked[0]] - check["scores"][ranked[1]]
        wins = 0
        if len(grouped) > 1:
            for i in range(len(grouped)):
                scores = {k: fmean(shifts[k][:i] + shifts[k][i + 1 :]) for k in bucket}
                wins += max(bucket, key=scores.get) == chosen
        stability.append(
            row(
                chosen,
                ranked[0],
                ranked[1],
                f"{gap:.5f}",
                wins if len(grouped) > 1 else "–",
            )
        )
    return [
        "The first half alone chose the files. As a diagnostic, applying the same ranking independently to the check half selected "
        + str(len(set(plans[m.STRONG]) & set(held[m.STRONG])))
        + " of the same six layers. The margin compares the top two check scores in each group of layers. The last column counts how often the original selection still led when leaving one of "
        + str(len(grouped))
        + " represented check problem groups out. These omissions overlap.",
        "",
        "| Original selection | Check leader | Next layer | Check margin | Still leads after omission |",
        "|---:|---:|---:|---:|---:|",
        *stability,
        "",
        "Subtract the control's mean shift from Contrast within each check problem group. The 95% intervals resample whole groups 2,000 times. The comparisons use one fixed random selection, and the shifts are in logit units at a single token. They measure neither answer quality nor bytes saved.",
        "",
        "| Comparison | Groups | Contrast minus comparison | 95% interval |",
        "|---|---:|---:|---:|",
        *differences,
        "",
    ]


def first_failure(facts, need, first):
    if facts["minimal"]:
        return "solved"
    if facts["correct"]:
        return "nonminimal"
    if not facts["first"]:
        if need and need[0] == "facts" and first == "web":
            return "web before facts"
        return "other first"
    return "final" if facts["sufficient"] else "incomplete"


def decision_audit(doc, scores):
    # Reconstruct public scoring keys separately in the two offline catalogs.
    g = trial.v.t.search.c.g
    catalog = read(g.h.x.h.SNAPSHOT)
    labels = {}
    decisions = {}
    for suffix, mod, records in zip(
        ("A", "B"), (g.t.task, g), trial.v.t.replay(doc, "direct"), strict=True
    ):
        for q, rec in zip(mod.panel(), records, strict=True):
            task = "Read " if q["need"] == "read" else "Search "
            key = (task + suffix, (q["name"], q["condition"], q["above"]))
            if q["uid"] != rec["uid"] or key in labels:
                raise ValueError("Mixed catalog cases")
            actions = rec["actions"]
            facts = g.e.score(q, actions, catalog, 24, mod.book)
            decisions[key] = facts
            labels[key] = first_failure(facts, g.e.NEEDS[q["need"]], actions[0][0])
    if len(labels) != 240 or {k for k, v in labels.items() if v == "solved"} != (
        scores["search"] | scores["reading"]
    ):
        raise ValueError("Loss audit disagrees with measured successes")
    return labels, decisions


def losses(doc, scores, baseline, teacher):
    labels, _ = decision_audit(doc, scores)
    for task in ("search", "reading"):
        lost = (baseline[task] & teacher[task]) - scores[task]
        kinds = Counter(labels[k] for k in lost)
        yield [
            task,
            len(lost),
            kinds["web before facts"],
            kinds["other first"],
            kinds["incomplete"],
            kinds["final"],
            kinds["nonminimal"],
        ]


def outputs(teachers):
    lines = []
    header = [
        "| File | Task | Solved | Teacher | Kept | Missing | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    available = [a for a in trial.ORDER if trial.marker(a, trial.TOOLS).exists()]
    if not available:
        return ["Search and whole-answer trials are pending.", ""]
    base = h.BASE.checked(h.BASE.key(s.WIDE, trial.b.DUAL), trial.TOOLS)
    original = trial.v.t.replay(read(trial.baseline()), "direct")
    golds = teachers()
    errors = []
    rows, costs = [], []
    for arm in available:
        hits = trial.tools(arm)
        doc = read(trial.marker(arm, trial.TOOLS))
        errors.extend(row(arm, *rec) for rec in losses(doc, hits, base, golds[1]))
        changed = broad.different(original, trial.v.t.replay(doc, "direct"))
        costs.append(
            row(
                arm,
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
                        *broad.earlier.overlap(gold[task], base[task], results),
                    )
                )
    lines.extend(
        [
            "Each student has 24 tokens per action in two offline catalogs. Task suffixes indicate the teacher budget. Gains and losses are relative to the wider Dual student within the teacher’s successes. Changed counts any difference in actions across all 240 episodes. Buffers report allocated model, adapter, compute and cache memory.",
            "",
            "| File | Changed | Buffers MiB | Seconds |",
            "|---|---:|---:|---:|",
            *costs,
            "",
            *header,
            *rows,
            "",
            "For each success shared by Dual and the 768-token teacher that a cut lost, classify the recorded actions retrospectively. A grounded correct decision with extra or reordered calls counts as nonminimal. Otherwise check the first action, including the required key. Web first means the initial call should have requested the fact database. Incomplete means a later required lookup was missing. Final means the evidence was available but the ending failed. Both tools use fixed offline records.",
            "",
            "| File | Task | Lost | Web first | Other first error | Incomplete | Final | Nonminimal |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *errors,
            "",
        ]
    )
    available = [a for a in trial.ORDER if trial.marker(a, trial.BROAD).exists()]
    if not available:
        return lines
    study = h.f.dataset()
    qs = study[0][0]
    gold = h.f.teacher(study)
    rows, costs = [], []
    for arm in ("parent", *available):
        _, runs, records = (
            h.ref.checked(s.WIDE, trial.b.DUAL, study)
            if arm == "parent"
            else trial.checked(arm, study)
        )
        hits, diff, games = broad.stable(runs, records, qs)
        if arm == "parent":
            reference = hits
        for task, target in gold.items():
            rows.append(
                row(
                    arm,
                    task,
                    *broad.earlier.overlap(target, reference[task], hits[task]),
                )
            )
        for order in trial.p.ORDERS:
            costs.append(
                row(arm, order, diff, games, *broad.r.parallel.cost(records[order]))
            )
    lines.extend(
        [
            "On the separate 224 questions and 24 games the two orders must agree. Pairs with a changed path and games with changed actions receive no credit. The time and token counts cover the whole panel.",
            "",
            *header,
            *rows,
            "",
            "| File | Order | Unstable pairs | Unstable games | Buffers MiB | Seconds | Tokens |",
            "|---|---|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    return lines


def report(teachers):
    if not m.INPUTS.exists():
        return []
    m.inputs()
    lines = [
        TITLE,
        "",
        "The [layer comparison](ACTIVATIONS.md#which-feed-forward-layers-should-stay-wide) uses 224 separate six-statement prompts. Only the first half determines where to retain width. Every placement keeps six layers wide and narrows the other 20. Selection uses activations from Dual’s own work. No answer labels enter the ranking.",
        "",
    ]
    if not m.RESULT.exists():
        return lines + [
            "The six-statement calibration prompts are verified. The layer measurements are pending.",
            "",
        ]
    info = m.checked()
    lines += selection(info)
    lines += selection_check(info, read(m.RESULT)["data"]["rows"])
    if not pack.DONE.exists():
        return lines + ["The physical files are pending.", ""]
    data = pack.checked()
    lines += [
        "The adapter is sliced directly from the wide file. Sliced narrows all 26 layers. The other files match one another in both parameter count and stored bytes.",
        "",
        "| File | Parameters | Bytes |",
        "|---|---:|---:|",
        row("parent", f"{pack.BASE_PARAMS:,}", f"{pack.BASE_BYTES:,}"),
        *[
            row(arm, f"{data[arm]['parameters']:,}", f"{data[arm]['bytes']:,}")
            for arm in m.ARMS
        ],
        "",
    ]
    return lines + outputs(teachers)
