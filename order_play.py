"""Fresh switch games with paired changes to the requested final sequence."""

import itertools
import math
import random

import live_reserve as live
import quick_reasoning as q
from cognition import games
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = live.STUDY / "order-play"
INPUTS = ROOT / "inputs.json"
PINNED = "b7e4e39945cbd384581e6778eeaa446d451cdb3c366357f5ab2bc01f6fe514a0"
KEYS = ("BQS", "UDG", "VNY", "LZR", "FPA", "TXM")
FILES = {
    k: q.FILES[k]
    for k in (
        "teacher",
        q.f.e.TRAINED,
        "distilled-plain",
        "distilled-energy",
        q.f.h.LEAD,
        q.f.SOURCE,
        "rank-reply",
        "rank-power-blocks",
    )
}
BASE = "distilled-plain"


def layouts():
    old = {
        x[0] for cases in (games(), live.pr.layouts(), live.layouts()) for x in cases
    }
    if old.intersection(KEYS) or len(set("".join(KEYS))) != 18:
        raise ValueError("Repeated button names")
    rng = random.Random(35641)
    perms = ["".join(x) for x in itertools.permutations("123")]
    tasks = []
    for buttons in KEYS:
        targets = rng.sample(perms, 6)
        for mapping, first in zip(perms, targets, strict=True):
            tasks.extend(
                [(buttons, mapping, first), (buttons, mapping, first[1:] + first[0])]
            )
    if len(set(tasks)) != 72:
        raise ValueError("Repeated final query")
    return tasks


def prompts():
    return live.pr.prompts([], layouts())


def inputs():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    ps = prompts()
    ids = live.pr.tokenize(tok, ps)["deliberating"]
    fp = digest((ps, ids))
    print("New panel", len(ps), fp, flush=True)
    if fp != PINNED:
        raise ValueError("Changed tokenizer")
    write(INPUTS, {"digest": fp, "ids": ids})


def cached():
    data = read(INPUTS)
    ps = prompts()
    if data["digest"] != PINNED or digest((ps, data["ids"])) != PINNED:
        raise ValueError("Prompt drift")
    return dict(zip(ps, data["ids"], strict=True))


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown player")
    return ROOT / (k + ".json")


def spec(k):
    return {
        **live.spec(k, "ordinary" if k == "teacher" else "reserve"),
        "cases": digest(layouts()),
        "inputs": PINNED,
        "layouts": digest((live.GAME, layouts())),
    }


def replay(data, plan):
    if data["plan"] != plan or data["digest"] != digest(data["run"]):
        raise ValueError("Unverified game panel")
    run = data["run"]
    actor = q.Recorded(None, live.BUDGET)
    actor.moves = list(run["moves"])
    games = live.play(actor, layouts(), budget=live.BUDGET)
    if actor.moves or games != run["games"]:
        raise ValueError("Mismatched moves")
    timings = []
    states = {"native"} if plan["mode"] == "ordinary" else {"limit", "closed", "early"}
    for elapsed, items in run["calls"]:
        if (
            not math.isfinite(elapsed)
            or elapsed <= 0
            or not 1 <= len(items) <= plan["batch"]
            or any(state not in states for _, state in items)
        ):
            raise ValueError("Invalid game timing")
        timings.extend(n for n, state in items)
    if timings != [n for _, outputs in run["moves"] for _, n, _ in outputs]:
        raise ValueError("Invalid response accounting")
    wins = {i for i, game in enumerate(games) if game["correct"]}
    both = {i // 2 for i in range(0, len(games), 2) if {i, i + 1} <= wins}
    changed = sum(
        a["moves"] != b["moves"] for a, b in zip(games[::2], games[1::2], strict=True)
    )
    return wins, both, changed


def consistency(run, pairs):
    """Do both final sequences imply the same button-to-lamp assignment?"""
    trials = layouts()
    finals = [i for i, g in enumerate(run["games"]) if len(g["moves"]) == 2]
    predictions = {}
    if finals:
        for i, (text, _, done) in zip(finals, run["moves"][2][1], strict=True):
            buttons, _, goal = trials[i]
            seq = text.strip()
            if done and sorted(seq) == sorted(buttons):
                predictions[i] = "".join(goal[seq.index(b)] for b in buttons)
    valid = {i for i in range(36) if {2 * i, 2 * i + 1} <= predictions.keys()}
    fixed = {i for i in valid if predictions[2 * i] == predictions[2 * i + 1]}
    if {i for i in fixed if predictions[2 * i] == trials[2 * i][1]} != pairs:
        raise ValueError("Contradictory inferred mappings")
    return {
        "missed": 36 - len(valid),
        "different": len(valid - fixed),
        "wrong": len(fixed - pairs),
        "correct": len(pairs),
        "tokens": sum(n for _, replies in run["calls"] for n, _ in replies),
        "seconds": sum(t for t, _ in run["calls"]),
    }


def run(k):
    cfg = spec(k)
    dest = marker(k)
    log = dest.with_suffix(".log")
    calls = []
    with live.runner(cfg, prompt_ids=cached(), run_log=log) as batch:
        actor = q.Recorded(live.Timed(batch, cfg["batch"], calls), live.BUDGET)
        items = live.play(actor, layouts(), budget=live.BUDGET)
    record = {"moves": actor.moves, "games": items, "calls": calls}
    data = {"plan": cfg, "run": record, "digest": digest(record)}
    score = replay(data, cfg)
    write(dest, data)
    if replay(read(dest), spec(k)) != score:
        raise ValueError("Replay mismatch")
    print(k, len(score[0]), len(score[1]), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "paired-play-inputs",
        INPUTS,
        ("./torch-run", "order_play.py", "inputs"),
        (live.INPUTS,),
    )
    for k in FILES:
        teacher = k == "teacher"
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if teacher
            else ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        )
        prereqs = [INPUTS, live.path(k, "ordinary" if teacher else "reserve")]
        if not teacher:
            prereqs.append(marker("teacher"))
        yield Work(
            "paired-play-" + k, marker(k), (*cmd, "order_play.py", k), tuple(prereqs)
        )


def paired_changes(reference, candidate):
    """Keep the two goals and all six mappings of each alphabet together."""
    if not (reference | candidate) <= set(range(36)):
        raise ValueError("Unknown game pair")
    out = []
    for key in KEYS:
        ids = {i for i, case in enumerate(layouts()[::2]) if case[0] == key}
        if len(ids) != 6:
            raise ValueError("Incomplete mapping group")
        out.append(len(candidate & ids) - len(reference & ids))
    if sum(out) != len(candidate) - len(reference):
        raise ValueError("Unbalanced labels")
    return out


def across_labels(results):
    from followups import row

    if BASE not in results:
        return []
    rows = []
    for k in ("distilled-energy", q.f.h.LEAD):
        if k not in results:
            continue
        changes = paired_changes(results[BASE][1], results[k][1])
        rows.append(
            row(
                FILES[k],
                *changes,
                sum(changes),
                sum(x > 0 for x in changes),
                sum(x < 0 for x in changes),
            )
        )
    if not rows:
        return []
    return [
        "### Does a sorting advantage repeat across button names?",
        "",
        "Within each of six alphabets, count how many hidden mappings the model solved under both goals. Subtract the count for the original Q3 order. Each difference lies between −6 and +6. Up and Down count alphabets that improved or worsened. The panel reuses the same six mapping patterns across alphabets.",
        "",
        "| Model | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 | Set 6 | Net | Up | Down |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    from followups import row
    from trained_report import overlap

    data = {k: read(marker(k)) for k in FILES if marker(k).exists()}
    results = {k: replay(v, spec(k)) for k, v in data.items()}
    if not results:
        return []
    lines = []
    stages = []
    for k, (wins, pairs, changed) in results.items():
        stats = []
        for ref in ("teacher", BASE):
            stats.extend(
                overlap(results[ref][1], pairs)
                if ref in results and k != ref
                else ["–"] * 3
            )
        lines.append(row(FILES[k], len(wins), len(pairs), changed, *stats))
        counts = consistency(data[k]["run"], pairs)
        stages.append(
            row(
                FILES[k],
                counts["missed"],
                counts["different"],
                counts["wrong"],
                counts["correct"],
                f"{counts['tokens']:,}",
                f"{counts['seconds']:.1f}",
            )
        )
    return [
        "## Does sorting help on new game labels and two goals?",
        "",
        "Use [six new label sets](ACTIVATIONS.md#can-the-student-reuse-a-mapping-for-two-goals) and all six hidden mappings. Change the requested final order while holding the mapping fixed. Each of the 36 pairs requires both game wins. Moves counts pairs with different exploration actions. Each reply has 768 tokens. Kept, Lost and Added compare complete pairs with the named reference on identical cases.",
        "",
        "| Model | Wins /72 | Pairs /36 | Moves | Teacher kept | Lost | Added | Plain Q3 kept | Lost | Added |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        "### Do the two final answers imply the same mapping?",
        "",
        "For each legal sequence, match each button to the lamp requested in that position. Of the 36 pairs, Incomplete lacks two legal sequences, Different implies two conflicting mappings, Same wrong implies one consistent but incorrect mapping and Correct solves both goals. Agreement measures consistency of the submitted actions. It cannot reveal what the model represented internally. Tokens include any controller tokens. Seconds sum the batched calls for all 72 games and exclude loading.",
        "",
        "| Model | Incomplete | Different | Same wrong | Correct | Tokens | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        *across_labels(results),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("inputs", *FILES))
    key = parser.parse_args().key
    if key == "inputs":
        inputs()
        cached()
    else:
        run(key)
