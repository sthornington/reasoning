"""Check collateral gains and losses against the actual 2.69B rule recipient."""

from collections import Counter

import gate_trial as independent
import reconstruction_report as rec
import rule_switch as r
from followups import row

NAMES = {r.BASE: "Recipient", r.INTACT: "Intact 3.22B", **r.ALL, **r.PHYSICAL}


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


def first_actions(cases, rows, scores):
    """Track valid initial lookups separately from choosing the right month."""
    counts = Counter()
    for q, record in zip(cases, rows, strict=True):
        if q["uid"] != record["uid"]:
            raise ValueError("Crossed action histories")
        condition = q["condition"]
        kind = record["actions"][0][0]
        counts[condition, kind] += 1
        counts[condition, "total"] += 1
    if any(counts[c, "total"] != 24 for c in ("card", "mismatch", "reading")):
        raise ValueError("Incomplete action groups")
    web = counts["card", "web"]
    answers = counts["card", "answer"]
    return [
        web,
        sum(c == "card" for _, c, _ in scores["first"]),
        answers,
        24 - web - answers,
        counts["mismatch", "web"],
        counts["reading", "web"],
    ]


def tool_results(actions=None):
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

            def measure(k, bench=bench, mode=mode, args=args):
                if actions is not None and bench is independent and mode == "direct":
                    scores, data = bench.checked_run(k, mode)
                    label = NAMES.get(k, "120B teacher")
                    actions.append(
                        row(label, *first_actions(bench.panel(), data["rows"], scores))
                    )
                    return scores
                return bench.checked(k, mode, **args)[0]

            teacher = measure("teacher")
            base = measure(r.BASE)
            for k, name in NAMES.items():
                if not bench.marker(k, mode).exists():
                    continue
                trial = base if k == r.BASE else measure(k)
                for title, metric in methods:
                    yield row(
                        budget,
                        source,
                        name,
                        title,
                        *retained(teacher[metric], base[metric], trial[metric]),
                    )


def reasoning(resources=None):
    import rule_fresh

    for panel, bench in {**rec.ua.PANELS, "fresh": rule_fresh}.items():
        if not bench.marker(r.BASE).exists():
            continue
        teacher = rec.get(bench, panel, "teacher")
        base = rec.get(bench, panel, r.BASE)
        for k, name in NAMES.items():
            if panel == "fresh" and k not in rule_fresh.FILES:
                continue
            if not bench.marker(k).exists():
                continue
            trial = base if k == r.BASE else rec.get(bench, panel, k)
            if panel == "fresh" and resources is not None:
                resources.append(
                    row(
                        name,
                        f"{trial['tokens']:,}",
                        f"{trial['seconds']:.1f}",
                        f"{trial['buffers']:,.1f}",
                    )
                )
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
    actions = []
    resources = []
    tools, unaided = list(tool_results(actions)), list(reasoning(resources))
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
            "Search requires the shortest correct sequence of independent tool calls and the right answer. The first catalog has 72 searches and the independent catalog has 120. Search pairs require both comparison directions on the same evidence, giving 36 and 60 pairs respectively. Each catalog adds 24 reading controls with the evidence supplied. Each budget uses its own teacher reference. Rows appear after a complete run.",
            "",
            "| Tokens | Catalog | File | Task | " + cols,
            "|---:|---|---|---|" + sep,
            *tools,
            "",
        ]
    if actions:
        lines += [
            "In the independent catalog, 24 requests supply the right exhibit card and omit the measurement. The first four columns count the initial action within 24 tokens. Right month is a subset of valid web calls. Other covers any remaining first action, including a cutoff. The last two columns count initial web calls when a measurement is supplied for the wrong month or the right one, with 24 requests each. Only the right month makes another lookup unnecessary.",
            "",
            "| File | Web | Right month | Answer | Other | Web if wrong month | Web if right month |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *actions,
            "",
        ]
    if unaided:
        lines += [
            "The earlier unaided panels allow 768 tokens. Main covers 112 pairs and 24 games. Repeat and [Fresh](ACTIVATIONS.md#do-the-generated-calculations-help-on-a-different-mix-of-problems) each cover 56 pairs and 12 games. Each reasoning pair needs both answers. Game wins require a successful interactive episode. These are development comparisons on other tasks.",
            "",
            "| Panel | File | Skill | " + cols,
            "|---|---|---|" + sep,
            *unaided,
            "",
        ]
    if resources:
        lines += [
            "Fresh costs include server buffers and batched time including games, excluding loading. Tokens count the 112 individual questions.",
            "",
            "| File | Tokens | Seconds | MiB |",
            "|---|---:|---:|---:|",
            *resources,
            "",
        ]
    return lines
