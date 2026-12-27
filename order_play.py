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


def report():
    from followups import row
    from trained_report import overlap

    results = {k: replay(read(marker(k)), spec(k)) for k in FILES if marker(k).exists()}
    if not results:
        return []
    lines = []
    for k, (wins, pairs, changed) in results.items():
        stats = []
        for ref in ("teacher", BASE):
            stats.extend(
                overlap(results[ref][1], pairs)
                if ref in results and k != ref
                else ["–"] * 3
            )
        lines.append(row(FILES[k], len(wins), len(pairs), changed, *stats))
    return [
        "## Does sorting help on new game labels and two goals?",
        "",
        "Use [six new label sets](ACTIVATIONS.md#can-the-student-reuse-a-mapping-for-two-goals) and all six hidden mappings. Change the requested final order while holding the mapping fixed. Each of the 36 pairs requires both game wins. Moves counts pairs with different exploration actions. Each reply has 768 tokens. Kept, Lost and Added compare complete pairs with the named reference on identical cases.",
        "",
        "| Model | Wins /72 | Pairs /36 | Moves | Teacher kept | Lost | Added | Plain Q3 kept | Lost | Added |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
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
