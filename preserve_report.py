"""Aggregate losses on the same earlier decisions under physical subset selection."""

from collections import Counter

import argument_progress as ap
import preserve_search as s
from followups import row
from width_study import read

p, t = s.p, s.t


def screen(data):
    start = data["initial"]
    values = data["options"]
    original = p.metrics(start)[0]

    def ok(v):
        return not any(p.losses(start, v["score"]))

    singles = [ok(v) for v in values if len(v["indices"]) == 1]
    for group in (values[: len(singles)], values[len(singles) :]):
        counts = Counter()
        for v in group:
            useful = p.metrics(v["score"])[0] < original
            valid = ok(v)
            parts = all(singles[i] for i in v["indices"])
            counts["improved"] += useful
            counts["valid"] += valid
            counts["both"] += useful and valid
            counts["rescue"] += not parts and valid
            counts["break"] += parts and not valid
        yield (
            len(group),
            *(counts[k] for k in ("improved", "valid", "both", "rescue", "break")),
        )


def outcomes(guide, width=s.WIDTH):
    base = s.f.z.w.pg.base(width)
    cfg, arms = s.inputs(guide, width)
    doc = read(s.marker(guide, width))
    models = s.verify(guide, doc, cfg, arms, width)
    totals = [
        row(t.WIDTHS[width], guide, label, *group)
        for label, group in zip(
            ("Individual", "Combined"), screen(doc["data"]), strict=True
        )
    ]
    scores = []
    for ix, fold in enumerate(("Fit", "Check")):
        initial = models[base]["physical"][ix]
        for k, model in models.items():
            r = model["physical"][ix]
            value, sets = p.metrics(r)
            losses = p.losses(initial, r)
            changed = len(s.u.changes(models[base]["drop"], model["drop"]))
            scores.append(
                row(
                    guide,
                    fold,
                    t.FILES[k],
                    changed,
                    f"{value:.4f}",
                    *(
                        item
                        for wins, lost in zip(sets, losses, strict=True)
                        for item in (len(wins), lost)
                    ),
                )
            )
    return totals, scores


def actions(keys):
    import gate_trial as g

    out = []
    for mode, limit in g.t.MODE.items():
        for k in dict.fromkeys(keys):
            if not g.marker(k, mode).exists():
                continue
            score, _ = g.checked(k, mode)
            rows = read(g.marker(k, mode))["data"]["rows"]
            starts = Counter(
                rec["actions"][0][0]
                for q, rec in zip(g.panel(), rows, strict=True)
                if q["need"] != "read"
            )
            counts = [
                starts[u] for u in ("web", "facts", "answer", "invalid", "cutoff")
            ]
            if sum(counts) != 120:
                raise ValueError("Incomplete first actions")
            out.append(
                row(
                    limit,
                    g.FILES[k],
                    *counts,
                    len(score["first"]),
                    len(score["minimal"]),
                    len(score["pairs"]),
                    len(score["reading"]),
                )
            )
    return out


def report():
    schedule = ["teacher"]
    totals, checks, tasks, costs = [], [], [], []
    for width in t.WIDTHS:
        base = s.f.z.w.pg.base(width)
        selections = []
        for g in s.ARMS:
            if s.marker(g, width).exists():
                a, b = outcomes(g, width)
                totals += a
                checks += b
                selections.extend(s.keys(g, width))
        if selections:
            schedule.extend(
                (base, *(s.f.keys(width, g)[0] for g in s.ARMS), *selections)
            )
            b, c = ap.deployed.comparisons(base, [base, *selections])
            tasks += b
            costs += c
    if not totals:
        return []
    lines = [
        "### Can a subset of the same exchanges preserve earlier reasoning?",
        "",
        "The [selection procedure](ACTIVATIONS.md#can-a-subset-of-the-same-exchanges-preserve-earlier-reasoning) tests the groups from each full-command edit at their true reduced width. Better means lower training tool loss. Preserved requires retaining every original correct answer, two-sided preference and complete command. Rescue counts combinations that pass preservation despite a failing component. Break counts failing combinations whose members passed individually. Combinations overlap.",
        "",
        "| Width | Guide | Trials | Tested | Better | Preserved | Both | Rescue | Break |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "The protected file optimizes tool loss subject to preservation. The tool subset minimizes it at the same number of exchanges, or any count if the protected search keeps the original. The two choices may coincide. Exact requires every answer token including termination. A preference requires the correct token to beat its paired alternative on both questions. Lost always counts changes on the same examples against the local cut. Fit and check use different questions. Check also changes reasoning wording and difficulty.",
        "",
        "| Guide | Set | File | Exchanges | Tool loss | Exact /32 | Lost | Pairs /16 | Lost | Preferences /16 | Lost | Commands /48 | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *checks,
        "",
        "Opening actions on 120 independent searches are mutually exclusive. Right requires a correct request including its argument. Done requires a supported verdict and the minimal sequence of calls. Pairs counts both comparison directions on the same exhibit and condition. Reading uses 24 additional prompts. The short run uses direct answers and the long run allows deliberation.",
        "",
        "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *actions(schedule),
        "",
    ]
    if tasks:
        lines += [
            "Autonomous successes and resources on the reloaded files. Gains and losses refer to changes on the reference successes since the original cut. All lost also counts losses on cases the reference missed.",
            "",
            "| Panel | Model | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *tasks,
            "",
            "| Panel | Model | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *costs,
            "",
        ]
    return lines
