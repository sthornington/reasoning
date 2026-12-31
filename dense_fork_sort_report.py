"""Aggregate physical cuts chosen from independent paired work histories."""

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
    rows, costs = [], []
    for arm in available:
        hits = trial.tools(arm)
        doc = read(trial.marker(arm, trial.TOOLS))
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
    lines += selection(m.checked())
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
