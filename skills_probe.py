"""Procedural short-answer tasks for isolating transfer from a larger teacher."""

import argparse
import calendar
import hashlib
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from ask_core import Core
from core_calibration import ROOT
from core_eval import SYSTEM
from infer import Student

LAB = ROOT / "teacher_transfer"
DOMAINS = ("anniversary", "inventory", "rate", "weekday", "rank", "difference")
SPLITS = {"fit": 78441, "dev": 118434, "test": 279643}
DAYS = list(calendar.day_name)
COLORS = [
    "red",
    "gray",
    "black",
    "yellow",
    "purple",
    "green",
    "brown",
    "pink",
    "gold",
    "orange",
    "blue",
    "white",
]


@dataclass(frozen=True)
class Case:
    uid: str
    domain: str
    prompt: str
    answer: str


def generate_cases(split, n, domains=DOMAINS):
    rng = random.Random(SPLITS[split])
    output = []
    seen = set()
    for i in range(n):
        y = rng.randrange(1830, 2016)
        m1, m2 = rng.sample(range(1, 13), 2)
        d1, d2 = rng.sample(range(1, 29), 2)
        gap = rng.randint(13, 68)
        birth = f"{y}-{m1:02}-{d1:02}"
        later = f"{y + gap}-{m2:02}-{d2:02}"
        value = gap - int((m2, d2) < (m1, d1))
        word = "".join(
            rng.choice("bcdfgklmnprstz") + rng.choice("aeiou") for _ in range(3)
        ).title()
        a, b, c = rng.sample(range(12, 69), 3)
        left = a + b + c
        group, each = rng.sample(range(3, 16), 2)
        cost = rng.randrange(2, min(45, group * each))
        day = rng.randrange(7)
        after = rng.choice([d for d in range(8, 62) if d % 7])
        ordered = rng.sample(COLORS, 5)
        position = rng.choice([1, 2, 3])
        which = ["first", "second", "third", "fourth"][position]
        links = list(pairwise(ordered))
        rng.shuffle(links)
        x, z = rng.sample(range(31, 121), 2)
        add = rng.randrange(12, 47)
        while x + add == z:
            add += 1
        prompts = {
            "fit": [
                f"{word} was born on {birth}. How old in completed years was {word} on {later}?",
                f"At {word} there were {left} chairs. Staff removed {a} in the morning and another {b} after lunch. How many remain?",
                f"{word} bought {group} boxes containing {each} pears apiece. After using {cost} pears, how many are left?",
                f"Today is {DAYS[day]}. What day of the week will it be {after} days from today?",
                " ".join(f"The {u} cart is in front of the {v} cart." for u, v in links)
                + f" Which cart is {which} from the front?",
                f"{word} has {x} cards and receives {add} more. A friend has {z} cards. What is the absolute difference between their final counts?",
            ],
            "dev": [
                f"A school founded on {birth} closed on {later}. For how many full years was {word} School open?",
                f"A trail is {left} km long. {word} hikes {b} km on Saturday and {a} km on Sunday. How many kilometers are left?",
                f"There are {each} seats per row and {group} rows at {word} Cinema. If {cost} seats are occupied, how many are vacant?",
                f"A library opened on a {DAYS[day]}. What weekday was it exactly {after} days later?",
                " ".join(
                    f"The {v} tower is shorter than the {u} tower." for u, v in links
                )
                + f" Which tower is {which} tallest?",
                f"A shed holds {z} tools. Another held {x} before {word} added {add}. By how many tools do the sheds now differ?",
            ],
            "test": [
                f"The launch of the ship {word} was on {birth}. At its sale on {later}, what was its age in whole years?",
                f"{word} started a trip with {left} liters of fuel. The first leg consumed {b} liters. The second used {a} liters. How many liters were still in the tank?",
                f"A printer produces {each} labels per minute. It ran for {group} minutes at {word}. Of the labels it printed, {cost} were defective. How many were good?",
                f"The {word} expedition set out on {DAYS[day]}. The return was {after} days after departure. On which weekday did it return?",
                " ".join(
                    f"The {u} stone weighs more than the {v} stone." for u, v in links
                )
                + f" What is the color of the {which} heaviest stone?",
                f"For one game {word} earned {x} points plus a bonus of {add}. The rival finished with {z} points. By how many points did the winner win?",
            ],
        }[split]
        answers = [
            value,
            c,
            group * each - cost,
            DAYS[(day + after) % 7],
            ordered[position],
            abs(x + add - z),
        ]
        for domain, prompt, answer in zip(DOMAINS, prompts, answers, strict=True):
            if domain not in domains:
                continue
            suffix = {"rank": "color", "weekday": "weekday name"}.get(domain, "integer")
            prompt += f" Give only the {suffix}."
            if prompt in seen:
                continue
            seen.add(prompt)
            output.append(Case(f"{split}-{domain}-{i}", domain, prompt, str(answer)))
    return output


def load_engine(which):
    if which in ("dense", "student", "middle"):
        return Student(kernels=False, role=which, direct=True)
    path = {"core": ROOT / "p8352" / "model", "wide": ROOT / "p9216" / "model"}.get(
        which, LAB / which / "model"
    )
    return Core(path)


def digest(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def evaluate(engine, cases, out, budget=12):
    start = time.monotonic()
    data = []
    groups = defaultdict(list)
    for r in cases:
        groups[r.domain].append(r)
    for domain, rows in groups.items():
        for j in range(0, len(rows), 48):
            batch = rows[j : j + 48]
            ans = engine.generate([(SYSTEM, r.prompt) for r in batch], budget)
            for row, (text, _, done) in zip(batch, ans, strict=True):
                data.append(
                    {
                        "uid": row.uid,
                        "domain": domain,
                        "pred": text if done else "",
                        "done": done,
                        "correct": done
                        and text.strip().casefold() == row.answer.casefold(),
                    }
                )
        part = [x for x in data if x["domain"] == domain]
        print(
            out.stem,
            domain,
            len(part),
            sum(x["correct"] for x in part),
            "unfinished",
            sum(not x["done"] for x in part),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(
            {
                "digest": digest(cases),
                "rows": data,
                "seconds": time.monotonic() - start,
            },
            indent=2,
        )
    )
    return data


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    a = p.parse_args()
    out = LAB / f"{a.split}-{a.n}" / f"{a.model}.json"
    if out.exists():
        raise FileExistsError(out)
    evaluate(load_engine(a.model), generate_cases(a.split, a.n, a.domains), out)
