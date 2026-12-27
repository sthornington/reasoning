"""Only aggregate outcomes for the unassisted, paired reasoning panel."""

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
            for k, hits, complete, cut in outcomes(read(path), identity, mode):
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
    return out
