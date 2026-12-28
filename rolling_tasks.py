"""Fresh, paired multi-step probes. Training and evaluation use disjoint generators."""

import random
from functools import lru_cache
from itertools import pairwise

from skills_probe import Case

KINDS = ("balance", "order", "grid", "evidence")


def panel(round_id, split, levels):
    # The immutable cases are safe to share, while callers can still shuffle
    # or extend their own list. Normalize a possibly mutable difficulty map.
    return list(_cases(round_id, split, tuple(levels[k] for k in KINDS)))


@lru_cache(maxsize=96)
def _cases(round_id, split, levels):
    if split not in ("fit", "eval") or round_id < 0:
        raise ValueError("Panel role")
    fit = split == "fit"
    rng = random.Random(202641217 + round_id * 2 + int(fit))
    rows = []
    for kind, level in zip(KINDS, levels, strict=True):
        if not 2 <= level <= 8:
            raise ValueError("Difficulty")
        for i in range(32 if fit else 16):
            if kind == "balance":
                packs = rng.randint(12, 59)
                size = rng.randint(7, 23)
                cost = [rng.randint(2, 11) for _ in range(level)]
                total = packs * size - sum(cost)
                if total < 5:
                    packs += 4
                    total += 4 * size
                noun = "tickets" if fit else "screws"
                a = rng.randint(1, total - 2)
                stem = (
                    f"Start with {packs} packs of {size} {noun} each. Remove these amounts in turn: "
                    if fit
                    else f"A box held {packs} trays, each containing {size} {noun}. Earlier withdrawals were "
                )
                stem += ", ".join(map(str, cost)) + ". "
                prompts = [
                    stem
                    + f"After taking out {b} more, how many remain? Give just the integer."
                    for b in (a, a + 1)
                ]
                answers = [str(total - b) for b in (a, a + 1)]
            elif kind == "order":
                names = rng.sample("ABCDEFGHIJKLMNOPQRSTUV", level + 2)
                relation = "taller" if fit else "faster"
                opposite = "shorter" if fit else "slower"
                edges = [
                    (
                        f"{b} is {opposite} than {a}."
                        if rng.randrange(2)
                        else f"{a} is {relation} than {b}."
                    )
                    for a, b in pairwise(names)
                ]
                rng.shuffle(edges)
                start = rng.randrange(1, len(names) - 1)
                word = "tallest" if fit else "fastest"
                prompts = [
                    " ".join(edges)
                    + f" Who has rank {j + 1} counting the {word} as 1? Return just the letter."
                    for j in (start, start + 1)
                ]
                answers = names[start : start + 2]
            elif kind == "grid":
                x, y = rng.randint(20, 89), rng.randint(20, 89)
                moves = []
                for _ in range(level):
                    direction = rng.choice(("left", "right", "up", "down"))
                    count = rng.randint(1, 9)
                    moves.append(f"{direction} {count}")
                axis = rng.choice("xy")
                end = "right" if axis == "x" else "up"
                step = rng.randrange(1, 9)
                stem = (
                    ("Move a marker" if fit else "Trace the drone's route")
                    + f" starting at (x,y)=({x},{y}). Right increases x and up increases y. Move "
                    + ", ".join(moves)
                    + ". "
                )
                prompts = [
                    stem
                    + f"Finally go {end} {n}. What is the final {axis} coordinate? Return an integer."
                    for n in (step, step + 1)
                ]
                change = (
                    {"right": 1, "left": -1} if axis == "x" else {"up": 1, "down": -1}
                )
                base = (x if axis == "x" else y) + sum(
                    change.get(m.split()[0], 0) * int(m.split()[1]) for m in moves
                )
                answers = [str(base + step), str(base + step + 1)]
            else:
                b = rng.randint(25, 84)
                diff = rng.randint(1, 11)
                small = bool(i % 2)
                context = "cold" if fit else "wet"
                wrong = "warm" if fit else "dry"
                records = [
                    f"{wrong} report {j}: A {rng.randint(5, 93)}, B {rng.randint(5, 93)}."
                    for j in range(level - 1)
                ]
                records.insert(
                    rng.randrange(level),
                    f"{context} report {rng.randint(40, 96)}: A {rng.randint(5, 93)}, B {b}. Correction replaces A with {{}}.",
                )
                need = "lower" if small else "higher"
                stem = (
                    f"Select the {need} result in {context} conditions only. Use corrections. "
                    + " ".join(records)
                    + " Reply A or B only."
                )
                prompts = [stem.format(v) for v in (b - diff, b + diff)]
                answers = ["A", "B"] if small else ["B", "A"]
            if answers[0] == answers[1]:
                raise RuntimeError("Question did not flip")
            for j in (0, 1):
                rows.append(
                    Case(
                        f"wave{round_id}-{split}-{kind}-{i}-{j}",
                        kind,
                        prompts[j],
                        answers[j],
                    )
                )
    if len({r.prompt for r in rows}) != len(rows):
        raise ValueError("Duplicate prompt")
    return tuple(rows)
