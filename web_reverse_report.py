"""Track the same wins lost to a full edit, restored or sacrificed by reversal."""

import preserve_report as pr
import web_reverse as r
from followups import row
from width_study import read


def compare(local, original, edited):
    return [
        len(local),
        len(original),
        len(edited),
        len((local - original) & edited),
        len(edited - original - local),
        len(original - edited),
    ]


def changes(guide, models):
    import gate_trial as g
    import writer_unaided as u

    details = []
    arms = [r.s.BASE, r.source(guide), *models]

    def stage(label, items):
        for metric in items[arms[0]]:
            for k in models:
                if k not in items:
                    continue
                details.append(
                    row(
                        label,
                        r.t.FILES[k],
                        metric,
                        *compare(
                            items[arms[0]][metric],
                            items[arms[1]][metric],
                            items[k][metric],
                        ),
                    )
                )

    for mode, limit in g.t.MODE.items():
        if not all(g.marker(k, mode).exists() for k in arms[:2]):
            continue
        items = {}
        for k in arms:
            if g.marker(k, mode).exists():
                stats = g.checked(k, mode)[0]
                items[k] = {
                    category: stats[category]
                    for category in ("minimal", "reading", "pairs")
                }
        stage(f"Tools {limit}", items)
    for label, bench in u.PANELS.items():
        if not all(bench.marker(k).exists() for k in arms[:2]):
            continue
        items = {}
        for k in arms:
            if bench.marker(k).exists():
                d = u.summary(read(bench.marker(k)), bench.spec(k), label)
                items[k] = {"pairs": d["pairs"], "games": d["wins"]}
        stage(label.title(), items)
    return details


def report():
    files = ["teacher", r.s.BASE]
    stats, detail, behavior, cost = [], [], [], []
    for guide in r.ARMS:
        if not r.marker(guide).is_file():
            continue
        models = r.verify(guide, read(r.marker(guide)), *r.inputs(guide))
        base = r.source(guide)
        arms = [base, *r.keys(guide)]
        files.extend(arms)
        for k in arms:
            for j, label in enumerate(("Fit", "Check")):
                item = models[k]["physical"][j]
                loss, sets = r.s.p.metrics(item)
                lost = r.s.p.losses(models[base]["physical"][j], item)
                stats.append(
                    row(
                        r.t.FILES[k],
                        label,
                        f"{loss:.4f}",
                        *(
                            x
                            for win, n in zip(sets, lost, strict=True)
                            for x in (len(win), n)
                        ),
                    )
                )
        detail += changes(guide, r.keys(guide))
        a, b = pr.ap.deployed.comparisons(base, arms)
        behavior += a
        cost += b
    if not stats:
        return []
    out = [
        "### Can reversing the late exchange restore reading without giving up searches?",
        "",
        "The [reversal experiment](ACTIVATIONS.md#can-reversing-the-late-exchange-restore-reading-without-giving-up-searches) puts one original group back at a time while keeping the other edits from each full-command search. All changes are fixed before testing. Lost counts successes of the corresponding full-command file.",
        "",
        "| Model | Panel | Tool loss | Exact /32 | Lost | Pairs /16 | Lost | Preferences /16 | Lost | Commands /48 | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stats,
        "",
        "Autonomous calls and reading on the independent catalog with the exported files.",
        "",
        "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *pr.actions(files),
        "",
    ]
    if detail:
        out += [
            "Recovered counts local successes lost in the full edit and solved after reversal. New counts questions missed by both earlier files. Lost counts successes of the full edit lost after reversal. Minimal requires a correct decision with the shortest permitted tool sequence.",
            "",
            "| Panel | File | Task | Local | Full | Reversal | Recovered | New | Lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
            *detail,
            "",
            "Gained and lost below count the same reference successes compared with the full-command file. All lost includes losses on questions the reference missed.",
            "",
            "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *behavior,
            "",
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *cost,
            "",
        ]
    return out
