"""Check collateral gains and losses against the actual 2.69B rule recipient."""

import gate_trial as independent
import reconstruction_report as rec
import rule_switch as r
from followups import row

NAMES = {r.BASE: "Recipient", r.INTACT: "Intact 3.22B", **r.ADAPTERS, **r.PHYSICAL}


def retained(teacher, previous, edited):
    prior = teacher & previous
    now = teacher & edited
    return [
        len(edited),
        len(teacher),
        len(prior),
        len(now),
        len(teacher - now),
        len(now - prior),
        len(prior - now),
        len(previous - edited),
    ]


def tool_results():
    for mode, budget in independent.t.MODE.items():
        for source, bench in [("First", independent.t), ("Independent", independent)]:
            if not bench.marker(r.BASE, mode).exists():
                continue
            args = {"keep_reading": True} if bench is independent.t else {}
            methods = [
                ("Search", "tools" if args else "minimal"),
                ("Search pairs", "pairs"),
                ("Reading", "reading"),
            ]
            teacher = bench.checked("teacher", mode, **args)[0]
            base = bench.checked(r.BASE, mode, **args)[0]
            for k, name in NAMES.items():
                if not bench.marker(k, mode).exists():
                    continue
                trial = base if k == r.BASE else bench.checked(k, mode, **args)[0]
                for title, metric in methods:
                    yield row(
                        budget,
                        source,
                        name,
                        title,
                        *retained(teacher[metric], base[metric], trial[metric]),
                    )


def reasoning():
    for panel, bench in rec.ua.PANELS.items():
        if not bench.marker(r.BASE).exists():
            continue
        teacher = rec.get(bench, panel, "teacher")
        base = rec.get(bench, panel, r.BASE)
        for k, name in NAMES.items():
            if not bench.marker(k).exists():
                continue
            trial = base if k == r.BASE else rec.get(bench, panel, k)
            for title, metric in [("Pairs", "pairs"), ("Games", "wins")]:
                yield row(
                    panel.capitalize(),
                    name,
                    title,
                    *retained(teacher[metric], base[metric], trial[metric]),
                )
            if k == r.BASE:
                continue
            for kind, hits in teacher["groups"].items():
                yield row(
                    panel.capitalize(),
                    name,
                    kind,
                    *retained(hits, base["groups"][kind], trial["groups"][kind]),
                )


def report():
    if not r.marker("teacher", "train").exists():
        return []
    tools, unaided = list(tool_results()), list(reasoning())
    cols = "Solved | Teacher | Recipient kept | File kept | Missed | Gained | Lost | All lost |"
    sep = "---:|---:|---:|---:|---:|---:|---:|---:|"
    if not tools and not unaided:
        return []
    lines = [
        "### Do the rule edits keep earlier reasoning and tool decisions?",
        "",
        "The recipient is the exact 2.69B file with four refitted projections used for every rule edit. Solved includes correct answers the teacher missed. Kept counts the same successes as the teacher. Missed counts the teacher successes absent from that file. Gained and Lost compare each file with the recipient on teacher successes. All lost counts every recipient success missing from the file, even when the teacher missed it. The intact row uses the same direction of comparison.",
        "",
    ]
    if tools:
        lines += [
            "Both catalogs require independent tool calls. Search requires the shortest correct sequence and answer out of 120 requests. Search pairs require both comparison directions on the same evidence out of 60 pairs. The 24 reading controls supply the complete evidence. Each budget uses its own teacher reference. Rows appear after a complete run.",
            "",
            "| Tokens | Catalog | File | Task | " + cols,
            "|---:|---|---|---|" + sep,
            *tools,
            "",
        ]
    if unaided:
        lines += [
            "The earlier unaided panels allow 768 tokens. Main covers 112 pairs and 24 games. Repeat covers 56 pairs and 12 games. Each reasoning pair needs both answers. Game wins require a successful interactive episode. These are development comparisons on other tasks.",
            "",
            "| Panel | File | Skill | " + cols,
            "|---|---|---|" + sep,
            *unaided,
            "",
        ]
    return lines
