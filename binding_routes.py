"""Distill missing assignments from a separate parcel-routing task."""

import itertools
import random
import re
from pathlib import Path
from string import ascii_uppercase

from download import MODELS
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = Path(".local/results/inquiry/parcel-routes")
TEACHER = ROOT / "teacher.json"
SEED = 542839
BUDGET = 768
ARMS = {
    "parcel-cut-hidden": "Parcel, inferred",
    "parcel-cut-shown": "Parcel, supplied",
    "parcel-cut-random": "Parcel, random sites",
}
SYSTEM = "There are three parcels and three numbered bays. Each parcel goes to exactly one bay and each bay gets exactly one parcel. Follow the requested output format."
# Exclude every button set used in the offline games, including reorderings.
RESERVED = ("JRW", "CEV", "FMZ", "GHK", "BHP", "NVY", "ABC", "JKL", "PQR", "XYZ")


def groups():
    rng = random.Random(SEED)
    excluded = {frozenset(v) for v in RESERVED}
    layouts = []
    while len(layouts) < 64:
        keys = "".join(rng.sample(ascii_uppercase, 3))
        if frozenset(keys) in excluded:
            continue
        excluded.add(frozenset(keys))
        a, b, c = rng.sample(keys, 3)
        i, j, k = rng.sample("123", 3)
        # A single observation changes the assignments of the last two bays.
        prompts = []
        for order in (j + k + i, i + k + j):
            pair = []
            for seen in (j, k):
                fixed = f"Parcels are {' '.join(keys)}.\nParcel {a} goes to bay {i}.\nParcel {b} goes to bay {seen}.\n"
                missing = next(x for x in "123" if x not in (i, seen))
                end = f"Give the parcel labels for bays {' then '.join(order)}. Return just three letters together."
                completed = fixed + f"Parcel {c} goes to bay {missing}.\n"
                assignments = {i: a, seen: b, missing: c}
                answer = "".join(assignments[x] for x in order)
                pair.append((fixed + end, completed + end, answer))
            prompts.extend(pair)
        layouts.append(prompts)
    questions = [q for group in layouts for row in group for q in row[:2]]
    if len(set(questions)) != len(questions):
        raise ValueError("Overlapping parcel questions")
    return layouts


def training():
    return groups()[:32]


def config():
    return {
        "version": 1,
        "teacher": list(MODELS["teacher"]),
        "budget": BUDGET,
        "seed": SEED,
        "cases": digest((SYSTEM, training())),
    }


def solve(question):
    """Independently enumerate layouts consistent with the visible evidence."""
    header, *facts, request = question.splitlines()
    keys = re.findall(r"\b[A-Z]\b", header)
    obs = re.findall(r"Parcel ([A-Z]) goes to bay ([123])\.", "\n".join(facts))
    order = re.findall(r"[123]", request)
    if (
        len(keys) != 3
        or len(set(keys)) != 3
        or set(order) != set("123")
        or len(order) != 3
        or not 2 <= len(obs) == len(facts) <= 3
    ):
        raise ValueError("Invalid routing question")
    options = [
        layout
        for layout in itertools.permutations(keys)
        if all(layout[int(index) - 1] == label for label, index in obs)
    ]
    if len(options) != 1:
        raise ValueError("Inconsistent or underdetermined assignment")
    return "".join(options[0][int(index) - 1] for index in order)


def verify(rows):
    selected = []
    total = 0
    for i, (batch, lessons) in enumerate(zip(rows, training(), strict=True)):
        valid = 0
        for response, (hidden, shown, answer) in zip(batch, lessons, strict=True):
            if not solve(hidden) == solve(shown) == answer:
                raise ValueError("Disagreement between assignment solvers")
            text, length, done = response
            if (
                not isinstance(text, str)
                or type(done) is not bool
                or not 1 <= length <= BUDGET
            ):
                raise ValueError("Invalid teacher record")
            valid += int(done and text.strip() == answer)
        total += valid
        if valid == len(lessons):
            selected.append(i)
    return total, selected


def checked():
    doc = read(TEACHER)
    if doc["config"] != config() or doc["digest"] != digest(doc["rows"]):
        raise ValueError("Changed teacher supervision")
    total, ids = verify(doc["rows"])
    return total, ids, doc["rows"]


def run():
    from teach_large import LargeTeacher

    cfg = config()
    engine = LargeTeacher(context=1536, memory_fraction=0.695)
    engine.thinking = True
    examples = training()
    rows = []
    for i in range(0, len(examples), 6):
        items = [(SYSTEM, q) for g in examples[i : i + 6] for q, _, _ in g]
        batch = engine.generate(items, BUDGET)
        if len(batch) != len(items):
            raise ValueError("Lost completions")
        rows.extend(
            [[list(v) for v in batch[j : j + 4]] for j in range(0, len(batch), 4)]
        )
        print("Parcel groups", len(rows), flush=True)
    total, ids = verify(rows)
    if cfg != config():
        raise ValueError("Changed examples")
    write(TEACHER, {"config": cfg, "rows": rows, "digest": digest(rows)})
    checked()
    print("Verified", total, "of 128, complete groups", len(ids), flush=True)


def teacher_job():
    from campaign import Work

    return Work(
        "parcel-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", "binding_routes.py"),
    )


if __name__ == "__main__":
    run()
