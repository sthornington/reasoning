"""Development-only induction, deduction and exploration. No network or evidence tools."""

import argparse
import itertools
import json
import random
import re
from pathlib import Path

from inquiry import ROOT, write
from skills_probe import LAB, digest

OUT = ROOT / "cognition"
ARC = Path(".local/arc-agi-2/data/training")
DIRECT = "Solve the puzzle. Return only the answer in the requested format."
GRID = (
    "Infer one grid transformation from the examples. Digits are colors. "
    "Return only the missing output grid, one row of digits per line, no spaces or explanation."
)
GAME = (
    "Learn how this panel works by testing two different buttons. "
    "Each button lights a different lamp. The mapping stays fixed in one game. "
    "Each test starts with all lamps off. Follow the requested format exactly."
)


def puzzles(seed=731161, count=32):
    rng = random.Random(seed)
    names = [
        "Ava",
        "Ben",
        "Cleo",
        "Dan",
        "Elio",
        "Fran",
        "Gus",
        "Hana",
        "Izzy",
        "Jules",
        "Kai",
        "Lou",
    ]
    for i in range(count):
        # Exactly one sign is true. Enumerate all hiding places, flip one sign only.
        while True:
            boxes = rng.sample(names, 4)
            signs = [
                (list(group), rng.choice([True, False]))
                for group in rng.sample(
                    list(itertools.combinations(boxes, 1))
                    + list(itertools.combinations(boxes, 2)),
                    4,
                )
            ]
            flip = rng.randrange(4)
            pair = []
            for k in (0, 1):
                clues = [
                    (name, pos ^ (k == 1 and j == flip))
                    for j, (name, pos) in enumerate(signs)
                ]
                wins = [
                    b
                    for b in boxes
                    if sum((b in n) == truth for n, truth in clues) == 1
                ]
                if len(wins) != 1:
                    break
                q = f"One of {', '.join(boxes)} holds a key. Exactly one of these four statements is true. "
                q += " ".join(
                    f"The holder is {'' if truth else 'not '}one of [{', '.join(n)}]."
                    for n, truth in clues
                )
                pair.append((q + " Who holds it? Give only the name.", wins[0]))
            if len(pair) == 2 and pair[0][1] != pair[1][1]:
                break
        for k, (q, a) in enumerate(pair):
            yield "logic", f"{i}-{k}", q, a
        # A compact first-person word riddle. Both variants use the same invented words.
        words = rng.sample(
            [
                "".join(w)
                for w in itertools.permutations(rng.sample("abcdefghkmnprstuvw", 5), 4)
            ],
            3,
        )
        ix = rng.sample(range(3), 3)

        for k in (0, 1):
            side = "last" if k else "first"
            a, b, c = [words[j] for j in ix]
            q = (
                f"I have three letters. My head is the {side} letter of {a}. "
                f"My tail is the second letter of {b}. My middle is the third letter of {c}. "
                "What am I? Give only the three lowercase letters."
            )
            yield "riddle", f"{i}-{k}", q, a[-1 if k else 0] + c[2] + b[1]


def grid(matrix):
    return "\n".join("".join(map(str, row)) for row in matrix)


def arc_prompts(task):
    shown = "".join(
        "Input\n" + grid(x["input"]) + "\nOutput\n" + grid(x["output"]) + "\n"
        for x in task["train"]
    )
    return [shown + "Input\n" + grid(x["input"]) + "\nOutput" for x in task["test"]]


def arc_tasks(n=16):
    files = sorted(ARC.glob("*.json"))
    if len(files) != 1000:
        raise ValueError("Install the pinned ARC-AGI-2 training data")
    random.Random(135811).shuffle(files)
    chosen = []
    for f in files:
        task = json.loads(f.read_text())
        ps = arc_prompts(task)
        if max(map(len, ps)) <= 1350:
            chosen.append((f.stem, ps, [grid(t["output"]) for t in task["test"]]))
            if len(chosen) == n:
                return chosen
    raise ValueError("Missing ARC tasks")


def games():
    rng = random.Random(28814)
    result = []
    for buttons in ("ABC", "JKL", "PQR", "XYZ"):
        for mapping in itertools.permutations("123"):
            target = "".join(rng.sample("123", 3))
            result.append((buttons, "".join(mapping), target))
    return result


def game_prompt(buttons, history, target):
    q = f"Buttons are {' '.join(buttons)}. Lamps are 1 2 3.\n" + history
    if history.count("\n") < 2:
        return GAME, q + "Which button will you test next? Give one letter only."
    return (
        GAME,
        q
        + f"Now give the three buttons for lamps {' then '.join(target)} in order. Return three letters together.",
    )


def play(engine, cases=None, *, budget=12, record_final=False):
    cases = games() if cases is None else cases
    states = [
        {"uid": str(i), "history": "", "moves": "", "correct": False, "done": True}
        for i in range(len(cases))
    ]
    for move in range(3):
        pending = [
            i for i, s in enumerate(states) if len(s["moves"]) == move and s["done"]
        ]
        if not pending:
            break
        ps = [
            game_prompt(cases[i][0], states[i]["history"], cases[i][2]) for i in pending
        ]
        for i, (text, _, done) in zip(
            pending, engine.generate(ps, budget), strict=True
        ):
            buttons, mapping, target = cases[i]
            s = states[i]
            if record_final and move == 2:
                s["final"] = text.strip() if done else ""
            s["done"] = bool(done)
            if not done:
                continue
            v = text.strip()
            if move < 2:
                if len(v) != 1 or v not in buttons or v in s["moves"]:
                    continue
                s["moves"] += v
                s["history"] += f"Test {v} lit lamp {mapping[buttons.index(v)]}.\n"
            else:
                s["correct"] = v == "".join(buttons[mapping.index(t)] for t in target)
    return states


def run(engine, label):
    dest = OUT / label

    def save(name, items, data):
        print(name, len(data), sum(x["correct"] for x in data), flush=True)
        write(dest / (name + ".json"), {"digest": digest(items), "rows": data})

    for kind in ("logic", "riddle"):
        if (dest / (kind + ".json")).exists():
            continue
        items = [(uid, q, a) for group, uid, q, a in puzzles() if group == kind]
        data = []
        for j in range(0, len(items), 16):
            batch = items[j : j + 16]
            replies = engine.generate([(DIRECT, q) for uid, q, a in batch], 16)
            for (uid, q, a), (text, _, done) in zip(batch, replies, strict=True):
                data.append(
                    {
                        "uid": uid,
                        "done": done,
                        "correct": done and text.strip().casefold() == a.casefold(),
                    }
                )
        save(kind, items, data)
    if not (dest / "game.json").exists():
        save("game", games(), play(engine))
    if (dest / "arc.json").exists():
        return
    tasks = arc_tasks()
    batch = [(GRID, p) for _, ps, _ in tasks for p in ps]
    replies = []
    for i in range(0, len(batch), 8):
        replies.extend(engine.generate(batch[i : i + 8], 512))
    it = iter(replies)
    data = []
    for uid, ps, answers in tasks:
        outputs = [next(it) for _ in ps]
        pred = [
            "\n".join(re.sub("[ \\t]", "", line) for line in s.strip().splitlines())
            for s, _, _ in outputs
        ]
        done = all(z[2] for z in outputs)
        data.append(
            {
                "uid": uid,
                "done": done,
                "correct": done and pred == answers,
                "formatted": done
                and all(
                    re.fullmatch(r"[0-9]+(?:\n[0-9]+)*", s)
                    and len(set(map(len, s.splitlines()))) == 1
                    for s in pred
                ),
            }
        )
    save("arc", tasks, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    label = p.parse_args().label
    if label == "teacher":
        from teach_large import LargeTeacher

        run(LargeTeacher(context=3072), label)
    elif label == "student_q6":
        from mac_core import server

        with server(
            LAB / "mac/Core-3B-Q6_K.gguf",
            ".local/llama.cpp/build/bin/llama-server",
            slots=8,
            context_per_slot=3072,
        ) as engine:
            run(engine, label)
    else:
        from skills_probe import load_engine

        run(load_engine(label), label)
