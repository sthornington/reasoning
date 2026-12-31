"""Sealed counterfactual puzzles in three answer vocabularies."""

import random
import secrets
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from typing import NamedTuple

import dense_compare_trial as t
import dense_rule_deadline as clock
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, j = t.c, t.j
SCRIPT = Path(__file__)
ROOT = c.ROOT / "forms"
SEAL = ROOT / "frozen.json"
TRAIN, TEST = SPLITS = ("train", "test")
KINDS = ("load", "total", "line", "switch")
CODES = {"word": ("YES", "NO"), "ab": ("A", "B"), "ba": ("B", "A")}
SYSTEM = clock.g.live.DIRECT
SIZES = {TRAIN: 288, TEST: 384}
BATCH = 24


class Case(NamedTuple):
    uid: str
    group: str
    kind: str
    side: int
    direction: int
    code: str
    prompt: str
    answer: str


def body(kind, i, parts, values, side, direction):
    name, other, third = parts
    limit, moving, fixed = values
    if kind in ("load", "total"):
        ask = "at least" if direction else "less than"
        v = moving[side]
        if kind == "load":
            text = f"Parcel {name} weighs {v} kg. Parcel {other} weighs {fixed} kg."
            question = f"Does parcel {name} weigh {ask} {limit} kg?"
            amount = v
        else:
            text = f"Crate {name} contains {v} red tiles and {fixed} blue tiles."
            question = f"Does crate {name} contain {ask} {limit} tiles in total?"
            amount = v + fixed
        return text + " " + question, (amount >= limit) == bool(direction)
    if kind == "line":
        # Swap the two ends, keep the middle and question separate.
        a, b = (name, other) if side else (other, name)
        clauses = [f"{a} finished ahead of {third}.", f"{third} finished ahead of {b}."]
        if i % 2:
            clauses.reverse()
        ask = "before" if direction else "after"
        return (
            f"In a race with no ties, {clauses[0]} {clauses[1]} Did {name} finish {ask} {other}?",
            side == direction,
        )
    if kind != "switch":
        raise ValueError("Unknown family")
    lights = [name, other, third]
    sequence = [lights[v] for v in moving]
    status = "on" if side else "off"
    end = "on" if direction else "off"
    text = f"Each button flips its own lamp between on and off. Lamp {name} starts {status}. Press these buttons once each in the order shown, including repeats: {', '.join(sequence)}. Is lamp {name} now {end}?"
    return text, (side ^ (sequence.count(name) % 2)) == direction


def generate(seed):
    rng = random.Random(seed)
    names = rng.sample([f"{a}{i}" for a in "JKMRTV" for i in range(10, 99)], 56 * 3)
    panels = {}
    for split, types in ((TRAIN, KINDS[:3]), (TEST, KINDS)):
        rows = []
        for kind in types:
            for i in range(8):
                tag = f"{split}-{kind}-{i}"
                parts = [names.pop() for _ in range(3)]
                limit = rng.randrange(48, 92)
                fixed = rng.randrange(12, 35)
                center = limit - fixed if kind == "total" else limit
                moving = [center - rng.randrange(1, 8), center + rng.randrange(1, 8)]
                if kind == "switch":
                    n = i % 4 + 1
                    moving = (
                        [0] * n + [1, 2] + [rng.randrange(1, 3) for _ in range(4 - n)]
                    )
                    rng.shuffle(moving)
                for side, direction in product(range(2), repeat=2):
                    question, truth = body(
                        kind, i, parts, (limit, moving, fixed), side, direction
                    )
                    for code, (yes, no) in CODES.items():
                        uid = f"{tag}-{side}-{direction}-{code}"
                        rule = f"Reply with {yes} for yes or {no} for no. Give only that answer."
                        rows.append(
                            Case(
                                uid,
                                tag,
                                kind,
                                side,
                                direction,
                                code,
                                question + " " + rule,
                                yes if truth else no,
                            )
                        )
        rng.shuffle(rows)
        panels[split] = rows
    validate(panels)
    return panels


def validate(panels):
    all_rows = panels[TRAIN] + panels[TEST]
    if (
        len({r.uid for r in all_rows}) != 672
        or len({r.prompt for r in all_rows}) != 672
    ):
        raise ValueError("Repeated cases")
    for split, rows in panels.items():
        if len(rows) != SIZES[split] or any(
            not r.group.startswith(split + "-") for r in rows
        ):
            raise ValueError("Split changed")
        families = KINDS if split == TEST else KINDS[:3]
        if Counter(r.kind for r in rows) != {k: 96 for k in families}:
            raise ValueError("Unbalanced domains")
        truth = {}
        wording = {}
        for q in rows:
            if q.answer not in CODES[q.code]:
                raise ValueError("Bad answer")
            key = (q.group, q.side, q.direction)
            value = q.answer == CODES[q.code][0]
            question = q.prompt.split(" Reply with ")[0]
            if (
                truth.setdefault(key, value) != value
                or wording.setdefault(key, question) != question
            ):
                raise ValueError("Encoding changes semantics")
        if len(truth) * 3 != len(rows) or any(
            truth[g, 1 - i, j] == v or truth[g, i, 1 - j] == v
            for (g, i, j), v in truth.items()
        ):
            raise ValueError("Missing counterfactual")


def spec():
    return {
        "driver": checksum(SCRIPT),
        "student": read(c.READY)["digest"],
        "baselines": read(t.t.u.DONE)["digest"],
        "teacher": clock.g.live.model_id("teacher"),
        "template": SYSTEM,
        "codes": list(CODES),
        "sizes": SIZES,
        "batch": BATCH,
    }


def study(file=SEAL):
    data = j.c.load(file, spec())
    panels = generate(data["seed"])
    if data["hashes"] != {k: digest(v) for k, v in panels.items()}:
        raise ValueError("Question seal changed")
    return panels


def freeze():
    if SEAL.exists():
        return study()
    ROOT.mkdir(parents=True, exist_ok=True)
    seed = secrets.randbits(64)
    panels = generate(seed)
    data = {"seed": seed, "hashes": {k: digest(v) for k, v in panels.items()}}
    j.c.save(SEAL, spec(), data, study)
    print("Verified distinct cases", SIZES, flush=True)


def job():
    from campaign import Work

    return Work(
        "forms-seal",
        SEAL,
        ("python3", "-B", SCRIPT.name, "seal"),
        (c.READY, t.marker(c.RESET, t.TOOLS)),
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        freeze()
