"""Only aggregate outcomes for the unassisted, paired reasoning panel."""

from statistics import mean

from followups import row
from infer import path_for
from reasoning_guard import MODES, ROOT, models, questions, validate
from skills_probe import LAB
from width_study import SEEDS, read

TITLES = {
    "balance": "Arithmetic",
    "order": "Ordering",
    "grid": "Coordinates",
    "evidence": "Corrections",
    "logic": "Logic",
    "riddle": "Riddles",
    "rule": "Grid rule",
    "game": "Switch game",
}


def outcomes(record, identity, mode):
    items, pairs, groups = validate(record, identity, mode)
    for k in groups:
        hits = {q.uid for q in questions() if q.domain == k and items[q.uid]}
        complete = {key for key in groups[k] if pairs[key]}
        cut = sum(not r["done"] for r in record["rows"] if r["domain"] == k)
        yield k, hits, complete, cut
    games = record["games"]
    success = {g["uid"] for g in games if g["correct"]}
    yield "game", success, success, sum(not g["done"] for g in games)


def by_mode(data):
    rows = []
    only_long = {}
    for (name, title), panels in data.items():
        if not all(mode in panels for mode in MODES):
            continue
        for k, label in TITLES.items():
            before, n = panels["direct"][k]
            after, m = panels["deliberating"][k]
            if name == "teacher":
                only_long[k] = after - before
            target = only_long[k]
            rows.append(
                row(
                    label,
                    title,
                    len(before),
                    len(after),
                    len(before & after),
                    len(after - before),
                    len(before - after),
                    n,
                    m,
                    len(target),
                    len(before & target) if name != "teacher" else "–",
                    len(after & target) if name != "teacher" else "–",
                )
            )
    if not rows:
        return []
    return [
        "### Which reasoning successes depend on the response mode?",
        "",
        "Each count is a complete pair or a game. Kept, Gained and Lost compare the same model at the two limits. Token counts are means per question across all responses, including unfinished ones. The game records omit lengths. The last three columns focus on units that the teacher solved only with deliberation. They count how many such units the student solves directly or with deliberation. The change in mode also changes the prompt, so it cannot isolate the effect of more tokens.",
        "",
        "| Capability | Model | Direct | Long | Kept | Gained | Lost | Direct tokens | Long tokens | Teacher gains | Recovered direct | Recovered long |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    out = [
        "## Does the edit preserve unaided thinking?",
        "",
        "This independent check uses 224 new prompts in 112 pairs and 24 interactive games. Each comparison uses the same per-response limit for the 120B teacher and each student. Direct allows 24 tokens and deliberating allows 768. We withhold tools and references. These examples are reserved for evaluation.",
        "",
        "Each row except the game has 32 questions and 16 pairs. A small change reverses the answer, and the pair counts only if both are correct. Grid rule uses new 3 by 3 grids and three demonstrations of a square symmetry. It is a synthetic test. In the switch game the model must test two different buttons and operate all three lamps in order. Every game counts as one unit. Cut counts unfinished replies or games. Losses count the teacher’s individual answers and complete units missed by the student on identical cases in the same mode.",
        "",
    ]
    candidates = [
        ("teacher", "120B"),
        *((n, f"{t} · {seed}") for seed in SEEDS for n, t in models(seed).items()),
    ]
    paired = {}
    games = []
    for mode in MODES:
        refs = {}
        rows = []
        for name, title in candidates:
            path = ROOT / name / (mode + ".json")
            if not path.is_file():
                continue
            identity = (
                path_for("teacher").name
                if name == "teacher"
                else read(LAB / name / "export.json")["digest"]
            )
            data = read(path)
            by_kind = paired.setdefault((name, title), {}).setdefault(mode, {})
            for k, hits, complete, cut in outcomes(data, identity, mode):
                if k == "game":
                    lengths = "–"
                    games.append(
                        row(
                            title,
                            mode,
                            *(
                                sum(len(g["moves"]) >= i for g in data["games"])
                                for i in (1, 2)
                            ),
                            sum(
                                g["done"] and len(g["moves"]) == 2
                                for g in data["games"]
                            ),
                            len(complete),
                            cut,
                        )
                    )
                else:
                    lengths = f"{mean(r['length'] for r in data['rows'] if r['domain'] == k):.1f}"
                by_kind[k] = (complete, lengths)
                if name == "teacher":
                    refs[k] = hits, complete
                    lost = miss = unique = "–"
                else:
                    a, b = refs[k]
                    lost, miss, unique = (
                        len(a - hits),
                        len(b - complete),
                        len(complete - b),
                    )
                rows.append(
                    f"| {TITLES[k]} | {title} | {len(hits)} | {len(complete)} | {lost} | {miss} | {unique} | {cut} |"
                )
        if rows:
            out.extend(
                [
                    f"### {mode.title()} reasoning",
                    "",
                    "| Capability | Model | Correct | Units | Answers lost | Units lost | Student only units | Cut |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                    *rows,
                    "",
                ]
            )
        else:
            out.extend([f"{mode.title()} comparisons await the teacher run.", ""])
    if games:
        out.extend(
            [
                "### Where does the switch game break down?",
                "",
                "On 24 hidden layouts, the model chooses its first test and receives feedback. Its second test must use another button. Each pair of distinct tests determines the entire mapping. Finished counts games with both tests and a completed final response. Correct requires the exact control sequence. A wrong or misformatted response fails that check.",
                "",
                "| Model | Mode | First test | Two tests | Finished | Correct | Cut |",
                "|---|---|---:|---:|---:|---:|---:|",
                *games,
                "",
            ]
        )
    return out + by_mode(paired)
