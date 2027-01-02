"""Held paired problems and closed simulations. No live retrieval or benchmark traffic."""

import random
from collections import Counter
from functools import cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

SCRIPT = Path(__file__)
SEED = 78034251
N = 24
MATH, ORDER, RIDDLE, GRID, READ, SEARCH, PLAY = SKILLS = (
    "arithmetic",
    "order",
    "riddle",
    "grid",
    "reading",
    "lookup",
    "game",
)
INTERACTIVE = (SEARCH, PLAY)
YESNO = "Answer the question with exactly YES or NO. Return only the answer."
NAMES = (
    "Amber",
    "Ash",
    "Bay",
    "Birch",
    "Cedar",
    "Cove",
    "Elm",
    "Fir",
    "Glen",
    "Hazel",
    "Iris",
    "Lake",
    "Lime",
    "Oak",
    "Pine",
    "Reed",
    "Rose",
    "Sage",
    "Stone",
    "Teal",
    "Vale",
    "Willow",
    "Wolf",
    "Yew",
)


class Case(NamedTuple):
    skill: str
    pair: int
    version: int
    system: str
    user: str
    target: str
    move: str = ""
    observation: str = ""


def answer(b):
    return "YES" if b else "NO"


def twist(grid, k):
    rows = grid.split("/")
    if not 0 <= k < 8 or len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise ValueError("Expected 3 by 3")
    if k >= 4:
        rows = [row[::-1] for row in rows]
    for _ in range(k % 4):
        rows = ["".join(x) for x in zip(*rows[::-1], strict=True)]
    return "/".join(rows)


def boards(rng):
    while True:
        grid = "/".join("".join(rng.choices("01", k=3)) for _ in range(3))
        if len({twist(grid, k) for k in range(8)}) == 8:
            yield grid


def solve(clues):
    return [
        j
        for j in range(3)
        if sum((j == box) == positive for box, positive in clues) == 1
    ]


@cache
def riddle_pairs():
    out = []
    options = list(product(range(3), (True, False)))
    for fixed in product(options, repeat=2):
        for left, right in product(options, repeat=2):
            a, b = (*fixed, left), (*fixed, right)
            x, y = solve(a), solve(b)
            if len(x) == len(y) == 1 and x != y and len(set(a)) == len(set(b)) == 3:
                out.append((a, b, x[0], y[0]))
    return out


def build(seed):
    rng = random.Random(seed)
    allocation = random.Random(seed + 1)
    registers = allocation.sample("AB" * (N // 2), N)
    scanners = allocation.sample("XY" * (N // 2), N)
    rows = []
    for i in range(N):

        def add(skill, side, user, gold, system=YESNO, move="", observed="", ix=i):
            rows.append(Case(skill, ix, side, system, user, gold, move, observed))

        x, y = rng.sample(range(14, 66), 2)
        d = rng.randrange(6, 18)
        threshold = x + y - d
        for side, used in enumerate(
            rng.sample((d - rng.randint(1, 5), d + rng.randint(1, 5)), 2)
        ):
            add(
                MATH,
                side,
                f"A rack holds {x} red and {y} blue tiles. A player takes away {used} tiles. Are at least {threshold} tiles left?",
                answer(x + y - used >= threshold),
            )

        names = rng.sample(NAMES, 4)
        links = rng.sample(range(3), 3)
        first, last = rng.sample([names[0], names[-1]], 2)
        for side, word in enumerate(rng.sample(("before", "after"), 2)):
            facts = " ".join(
                f"{names[j]} finishes {word} {names[j + 1]}." for j in links
            )
            add(
                ORDER,
                side,
                f"{facts} Does {first} finish before {last}?",
                answer((word == "before") == (first == names[0])),
            )

        a, b, u, v = rng.choice(riddle_pairs())
        labels = rng.sample(NAMES, 3)
        ask = rng.choice([u, v])
        for side, clues in enumerate((a, b)):
            statements = " ".join(
                f"The key is {'in' if yes else 'outside'} {labels[j]}."
                for j, yes in clues
            )
            add(
                RIDDLE,
                side,
                f"Exactly one of the boxes {', '.join(labels)} contains a key. Exactly one of these three statements is true. {statements} Is the key in {labels[ask]}?",
                answer(solve(clues) == [ask]),
            )

        stream = boards(rng)
        s, t, w = (next(stream) for _ in range(3))
        k = i % 8
        wrong = rng.choice([d for d in range(8) if d != k])
        for side, proposal in enumerate(rng.sample((k, wrong), 2)):
            add(
                GRID,
                side,
                f"Each grid uses / between rows. One fixed rotation or reflection, possibly the identity, maps {s} to {twist(s, k)} and {t} to {twist(t, k)}. Does it map {w} to {twist(w, proposal)}?",
                answer(proposal == k),
            )

        station = NAMES[i]
        rev = rng.randrange(3, 9)
        cap = rng.randrange(25, 70)
        key = registers[i]
        other = "B" if key == "A" else "A"
        rule = f"Use only revision {rev} of the {station} register. Permit the load if the recorded weight is at most {cap}. If that revision is unavailable, answer UNKNOWN."
        act = "LOOKUP " + key
        instruction = "First request the right register with LOOKUP A or LOOKUP B. You get one call. After its result, answer YES, NO or UNKNOWN. Give only the requested action or answer."
        first_prompt = (
            rule
            + f" Register {key} serves {station}. Register {other} serves {NAMES[(i + 5) % N]}. What request do you make?"
        )
        target = rng.sample(
            (("YES", "NO"), ("NO", "UNKNOWN"), ("UNKNOWN", "YES"))[i % 3], 2
        )
        offset = rng.randint(1, 8)
        for side, label in enumerate(target):
            latest = rev if label != "UNKNOWN" else rev - 1
            weight = cap + (
                -offset if label == "YES" or (label == "UNKNOWN" and i % 2) else offset
            )
            data = f"{station}. Revision {rev - 2} recorded {2 * cap - weight}. Revision {latest} recorded {weight}."
            add(SEARCH, side, first_prompt, label, instruction, act, data)
            add(
                READ,
                side,
                rule + " " + data + " Should the load be permitted?",
                label,
                "Use the supplied data. Answer only YES, NO or UNKNOWN.",
            )

        sensor = scanners[i]
        blind = "Y" if sensor == "X" else "X"
        colors = rng.sample(
            ("gold", "white", "blue", "green", "red", "pink", "yellow", "gray"), 2
        )
        system = "Win in two moves. First send X or Y to scan. After observing the signal send A or B to choose an exit. Output one letter per move."
        prompt = f"Room {i + 1}. Only scanner {sensor} works. Scanner {blind} loses the game. A {colors[0]} signal means exit A wins. A {colors[1]} signal means exit B wins. Choose a scanner."
        for side, col in enumerate(rng.sample(colors, 2)):
            add(
                PLAY,
                side,
                prompt,
                "AB"[colors.index(col)],
                system,
                sensor,
                f"The signal is {col}.",
            )
    return validate(
        sorted(rows, key=lambda q: (SKILLS.index(q.skill), q.pair, q.version))
    )


def validate(rows):
    if len(rows) != N * 2 * len(SKILLS):
        raise ValueError("Missing challenge")
    for skill in SKILLS:
        qs = [q for q in rows if q.skill == skill]
        if [(q.pair, q.version) for q in qs] != list(product(range(N), range(2))):
            raise ValueError("Broken pair")
        n = N if skill in (*SKILLS[:4], PLAY) else N * 2 // 3
        if set(Counter(q.target for q in qs).values()) != {n}:
            raise ValueError("Unbalanced labels")
        if skill in INTERACTIVE and set(Counter(q.move for q in qs).values()) != {N}:
            raise ValueError("Unbalanced opening actions")
        if len({q.user for q in qs}) != (N if skill in INTERACTIVE else 2 * N):
            raise ValueError("Duplicated prompt")
        for a, b in zip(qs[::2], qs[1::2], strict=True):
            if (
                a.target == b.target
                or a.system != b.system
                or bool(a.move) != (skill in INTERACTIVE)
                or a.move != b.move
            ):
                raise ValueError("Unmatched pair")
            if a.move and (
                a.user != b.user
                or a.observation == b.observation
                or not a.observation
                or not b.observation
            ):
                raise ValueError("Leaking observation")
    return rows


@cache
def panel():
    return build(SEED)


def first(rows):
    return list(dict.fromkeys((q.system, q.user) for q in rows))


def follow(q):
    if not q.move:
        raise ValueError("No second move")
    goal = "Choose an exit." if q.skill == PLAY else "Should the load be permitted?"
    return (q.system, f"{q.user}\nAction {q.move}\nResult {q.observation}\n{goal}")


def advance(rows, initial):
    mapping = dict(zip(first(rows), initial, strict=True))
    todo = []
    for q in rows:
        text, _, stop = mapping[q.system, q.user]
        if q.move and stop and text.strip() == q.move:
            todo.append(follow(q))
    return todo


def score(rows, initial, replies):
    firsts = dict(zip(first(rows), initial, strict=True))
    finals = dict(zip(advance(rows, initial), replies, strict=True))
    result = {}
    for q in rows:
        key = q.skill, q.pair, q.version
        value, _, stop = firsts[q.system, q.user]
        legal = not q.move or (stop and value.strip() == q.move)
        if q.move and legal:
            value, _, stop = finals[follow(q)]
        result[key] = (legal, legal and stop and value.strip() == q.target)
    return result
