"""Hold both observations fixed and compare one command with three separate queries."""

import re

from cognition import GAME, game_prompt
from infer import path_for
from inquiry import write
from skills_probe import LAB, digest
from switch_study import ARMS, MODES, ROOT, edited, source
from width_study import SEEDS, read

LIMIT = MODES["direct"]


def cases():
    from reasoning_guard import ROOT as RETENTION
    from reasoning_guard import layouts, validate

    raw = read(RETENTION / "teacher/direct.json")
    validate(raw, path_for("teacher").name, "direct")
    result = []
    for g, (buttons, mapping, target) in zip(raw["games"], layouts(), strict=True):
        if len(g["moves"]) != 2:
            raise ValueError("Missing observation")
        history = g["history"]
        full = game_prompt(buttons, history, target)
        stem = f"Buttons are {' '.join(buttons)}. Lamps are 1 2 3.\n" + history
        singles = [
            (GAME, stem + f"Now give the button for lamp {t}. Return one letter.")
            for t in target
        ]
        key = "".join(buttons[mapping.index(t)] for t in target)
        result.append((key, full, singles, g["correct"]))
    return result


def score(key, answers):
    (text, _, done), *singles = answers
    if (
        len(singles) != 3
        or len(set(key)) != 3
        or any(not 0 <= r[1] <= LIMIT or (not r[2] and r[0]) for r in answers)
    ):
        raise ValueError("Invalid sequence replay")
    cleaned = re.sub(r"[\s,;>→-]", "", text)
    if not done:
        form = "cut"
    elif text == key:
        form = "exact"
    elif cleaned == key:
        form = "separators"
    elif sorted(cleaned) == sorted(key):
        form = "permutation"
    else:
        form = "other"
    selected = all(
        d and t == letter for (t, _, d), letter in zip(singles, key, strict=True)
    )
    return form, selected


def summarize(record, fp, items):
    if record["model"] != fp or record["panel"] != digest((LIMIT, items)):
        raise ValueError("Changed sequence test")
    counts = dict.fromkeys(
        (
            "exact",
            "separators",
            "permutation",
            "other",
            "cut",
            "split",
            "gained",
            "lost",
        ),
        0,
    )
    for answers, (key, *_) in zip(record["rows"], items, strict=True):
        form, selected = score(key, answers)
        counts[form] += 1
        counts["split"] += selected
        counts["gained"] += selected and form != "exact"
        counts["lost"] += not selected and form == "exact"
    return counts


def run(engine, name, fp):
    if engine.thinking:
        raise ValueError("Sequence replay uses direct mode")
    items = cases()
    dest = ROOT / name / "sequence.json"
    if dest.is_file():
        return summarize(read(dest), fp, items)
    # Keep the command batch identical to the teacher's original final turn.
    batches = [[x[1] for x in items], *zip(*(x[2] for x in items), strict=True)]
    outputs = [engine.generate(list(b), LIMIT) for b in batches]
    rows = [
        [(v.strip() if d else "", n, d) for v, n, d in answers]
        for answers in zip(*outputs, strict=True)
    ]
    result = {"model": fp, "panel": digest((LIMIT, items)), "rows": rows}
    summary = summarize(result, fp, items)
    write(dest, result)
    return summary


def results():
    from followups import row

    lines = [
        "### Did the sequence format hide correct button choices?",
        "",
        "Replay the two observations from each of the 120B teacher’s 24 direct games for every model. First repeat the original request. Then ask for the three lamps independently. All replies use direct mode. Each call allows 24 tokens, so splitting the request triples the number of calls and total allowance. We never feed a previous answer back to the model. This diagnoses use of the supplied history. Interactive scores stay unchanged.",
        "",
        "The first five counts partition the repeated one-call answers. Separators allows only additional whitespace, commas, semicolons, dashes or arrows. Wrong order has exactly the three buttons in a different order after removing those separators. Split requires all three exact single letters. Gained and lost compare split with strict one-call success on the same layouts. The original game retained scores only, so these are new generations.",
        "",
    ]
    table = []
    models = [("teacher", "120B")]
    for seed in SEEDS:
        models.append((source(seed), f"Unchanged · {seed}"))
        models.extend((edited(seed, k), f"{t} · {seed}") for k, t in ARMS.items())
    for name, title in models:
        f = ROOT / name / "sequence.json"
        if not f.is_file():
            continue
        fp = (
            path_for("teacher").name
            if name == "teacher"
            else read(LAB / name / "export.json")["digest"]
        )
        counts = summarize(read(f), fp, cases())
        table.append(row(title, *counts.values()))
    if table:
        return [
            *lines,
            "| Model | Exact | Separators | Wrong order | Other | Cut | Split | Gained | Lost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
        ]
    return [*lines, "Replay is pending.", ""]
