"""Development and held-out tests of short reasoning, retrieval and factual recall."""

import argparse
import hashlib
import itertools
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass

from core_calibration import ROOT, packed, path, split_text
from core_fit import loss, ntext
from tasks import Search, dataset, make_tasks, normalize

SYSTEM = "Solve the problem. Return only the requested answer, without any explanation. If a required fact is absent, return UNKNOWN."
MEMORY = "Use your general knowledge. Give only the shortest factual answer without explanation."
LOOKUP = "Consult the local directory. Give only the exact search key needed for the next record. A key is a single name. Do not explain."
SEEDS = {"dev": 4759, "test": 79183}


@dataclass(frozen=True)
class Problem:
    uid: str
    kind: str
    prompt: str
    target: str


def recall_questions():
    # Exclude pilot support and a conservative superset of the prose calibration data.
    blocked = set(split_text("fit")[:2000])
    blocked.update(i for t in make_tasks()[0] for i in t.evidence)
    seen = {}
    for row in dataset():
        q = row["question_decomposition"][0]
        prompt = q["question"].strip()
        if not prompt.endswith("?") or "#" in prompt or not normalize(q["answer"]):
            continue
        p = row["paragraphs"][q["paragraph_support_idx"]]
        if f"{p['title']} — {p['paragraph_text']}" in blocked:
            continue
        seen.setdefault(prompt, q["answer"])
    pairs = sorted(seen.items())
    random.Random(182).shuffle(pairs)
    return pairs


def name(rng, used):
    while True:
        token = "".join(
            rng.choice("bcdfghjklmnprstvw") + rng.choice("aeiou") for _ in range(3)
        ).title()
        if token not in used:
            used.add(token)
            return token


def problems(split, n):
    if split not in SEEDS or not 1 <= n <= 256:
        raise ValueError("Unknown split or size")
    if split == "dev" and n > 128:
        raise ValueError("Reserve recall questions for test")
    rng = random.Random(SEEDS[split])
    used = set()
    rows = []
    docs = []
    queries = []
    memory = recall_questions()
    offset = 0 if split == "dev" else 128
    for i in range(n):
        uid = f"{split}-{i}"
        a, b, c = rng.sample(range(11, 60), 3)
        things = rng.sample(["red", "blue", "gray", "pink", "green", "gold"], 4)
        if i % 2 == 0:
            if split == "dev":
                text = f"A library has {a + b} books. A reader borrows {a}. A donor adds {c}. How many books are there now?"
                expected = b + c
            else:
                text = f"A depot started with {a + c} crates. It received {b} more and then shipped out {c}. How many crates remain?"
                expected = a + b
            text += " Reply with an integer."
        else:
            pairs = list(itertools.pairwise(things))
            rng.shuffle(pairs)
            if split == "dev":
                text = (
                    " ".join(f"The {x} car is ahead of the {y} car." for x, y in pairs)
                    + " Which car leads? Give only the color."
                )
                expected = things[0]
            else:
                text = (
                    " ".join(f"The {y} flag is below the {x} flag." for x, y in pairs)
                    + " Which flag is at the bottom? Give only the color."
                )
                expected = things[-1]
        rows.append(Problem(uid, "reason", text, str(expected)))
        first, second, other = [name(rng, used) for _ in range(3)]
        x, y, z = rng.sample(range(100, 999), 3)
        if split == "dev":
            question = f"Which room is assigned to the manager of the {first} project?"
            row = f"The {first} project is managed by {second}."
            record = f"{second} works in room"
            decoy = f"{other} works in room {z}."
        else:
            question = (
                f"What is the berth number of the ship carrying the {first} shipment?"
            )
            row = f"The {first} shipment is on the ship {second}."
            record = f"The ship {second} is at berth"
            decoy = f"The ship {other} is at berth {z}."
        order = [0, 1, 2]
        rng.shuffle(order)
        for typ, val in [("supplied", x), ("changed", y), ("missing", None)]:
            data = [row, decoy, f"{record} {val}." if val else ""]
            combined = " ".join(data[j] for j in order if data[j])
            prompt = f"{combined}\n{question} Give just the number or UNKNOWN."
            rows.append(Problem(uid, typ, prompt, str(val or "UNKNOWN")))
        # A separate directory and entity family prevents a supplied prompt containing
        # the lookup target. Sessions are stateless and the index is available only here.
        event, site, unused = [name(rng, used) for _ in range(3)]
        year = rng.randrange(1820, 2000)
        start = year - rng.randrange(12, 74)
        if split == "dev":
            key = f"The {event} festival was held at {site} Hall in {year}."
            value = f"{site} Hall first opened in {start}."
            question = f"How many years after its opening did the hall host the {event} festival?"
            clue = "Which hall name should be used to look up its opening year?"
        else:
            key = f"The {event} race was won by the boat {site} in {year}."
            value = f"The boat {site} was built in {start}."
            question = f"How many years elapsed between construction and victory for the boat that won the {event} race?"
            clue = "Which boat name should be used to find its construction year?"
        docs.extend([key, value, f"The {unused} record was filed in {year - 3}."])
        queries.append((uid, question, key, value, clue, year - start))
        question, answer = memory[offset + i]
        rows.append(Problem(uid, "recall", question, answer))
    rng.shuffle(docs)
    return rows, queries, docs


def generate(engine, prompts, limit=32):
    answers = []
    for i in range(0, len(prompts), 32):
        answers.extend(engine.generate(prompts[i : i + 32], limit))
    return answers


def grade(uid, kind, target, response, **extras):
    text, length, done = response
    return {
        "uid": uid,
        "kind": kind,
        "correct": bool(
            done and normalize(text) and normalize(text) == normalize(target)
        ),
        "truncated": not done,
        "length": length,
        "answer": text if done else "",
        **extras,
    }


def run_tasks(engine, inputs):
    rows, queries, docs = inputs
    results = []
    # Keep batch membership fixed across every variant.
    for kind in sorted({r.kind for r in rows}):
        group = [r for r in rows if r.kind == kind]
        outputs = generate(
            engine, [(MEMORY if kind == "recall" else SYSTEM, r.prompt) for r in group]
        )
        results.extend(
            grade(r.uid, r.kind, r.target, result)
            for r, result in zip(group, outputs, strict=True)
        )
    search = Search(docs)
    lookups = generate(
        engine,
        [
            (LOOKUP, f"Question: {q}\nFirst result: {k}\n{clue}")
            for _, q, k, _, clue, _ in queries
        ],
        16,
    )
    prompts = []
    for (uid, q, k, v, _, _), (text, _, done) in zip(queries, lookups, strict=True):
        ids = (
            search.query(text.strip(), 2)
            if done and 1 <= len(text.split()) <= 6
            else []
        )
        results.append(
            {
                "uid": uid,
                "kind": "query",
                "answer": text if done else "",
                "correct": search.ids[v] in ids,
                "truncated": not done,
            }
        )
        evidence = " ".join([k] + [docs[i] for i in ids if docs[i] != k])
        prompts.append((SYSTEM, f"{evidence}\n{q} Give just an integer or UNKNOWN."))
    answers = generate(engine, prompts)
    found = {r["uid"]: r["correct"] for r in results if r["kind"] == "query"}
    for (uid, _, _, _, _, target), response in zip(queries, answers, strict=True):
        row = grade(uid, "search", target, response)
        row["correct"] = row["correct"] and found[uid]
        results.append(row)
    return results


def summarize(rows):
    indexed = defaultdict(dict)
    for row in rows:
        assert row["uid"] not in indexed[row["kind"]]
        indexed[row["kind"]][row["uid"]] = row["correct"]
    indexed["both"] = {
        k: v and indexed["changed"][k] for k, v in indexed["supplied"].items()
    }
    return {kind: sum(group.values()) for kind, group in indexed.items()}


def evaluate(engine, inputs, language, file):
    start = time.monotonic()
    results = run_tasks(engine, inputs)
    losses = loss(engine, language)
    data = {
        "variant": file.stem,
        "parameters": ntext(engine),
        "cases": sum(r.kind == "reason" for r in inputs[0]),
        "digest": hashlib.sha256(
            repr(("short-v2", SYSTEM, MEMORY, LOOKUP, inputs)).encode()
        ).hexdigest(),
        "nll": sum(losses) / len(losses),
        "correct": summarize(results),
        "truncated": sum(row["truncated"] for row in results),
        "seconds": round(time.monotonic() - start, 2),
    }
    print(json.dumps(data), flush=True)
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(
        json.dumps({"summary": data, "losses": losses, "rows": results}, indent=2)
    )
    return data


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    from core_fit import edit, get_grams, remember, restore
    from infer import Student

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "energy:8640:none",
            "energy:8640:0.15",
            "energy:6912:0.15",
            "random:8640:0.15",
        ],
    )
    p.add_argument("--n", type=int, default=32)
    args = p.parse_args()
    out = ROOT / "dev2"
    inputs = problems("dev", args.n)
    engine = Student(kernels=True)
    language = packed(engine.tok, "dev", 16).to("cuda")
    with torch.no_grad():
        evaluate(engine, inputs, language, out / "parent.json")
        original = remember(engine)
        grams = get_grams(engine, "student", 436, 256)
        sensitivity = torch.load(
            path("student", 436, 256) / "sensitivity.pt", weights_only=True
        )
        for spec in args.variants:
            rule, width, ridge = spec.split(":")
            edit(
                engine,
                original,
                grams,
                int(width),
                rule,
                None if ridge == "none" else float(ridge),
                436,
                sensitivity,
            )
            evaluate(engine, inputs, language, out / (spec.replace(":", "-") + ".json"))
            restore(engine, original)
