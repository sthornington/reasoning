"""Fresh tasks for candidate confirmation after inspecting the first held-out results."""

import argparse
import hashlib
import json
import random
from itertools import pairwise
from pathlib import Path

from ask_core import Core
from core_calibration import ROOT, packed
from core_eval import Problem, evaluate, generate
from infer import Student
from validation import instructions


def audit_inputs(n=256):
    rng = random.Random(813622)
    rows, queries, docs = [], [], []
    used = set()

    def name():
        while True:
            k = "".join(
                rng.choice("bjklmnrstvw") + rng.choice("aeiou") for _ in range(4)
            ).title()
            if k not in used:
                used.add(k)
                return k

    for i in range(n):
        uid = f"audit-{i}"
        a, b, c = rng.sample(range(14, 58), 3)
        if i % 2 == 0:
            if i % 4 == 0:
                question = f"A storeroom contained {a + b + c} lamps. Technicians took {a} on Monday and {c} on Tuesday. How many remain? Return one number."
                target = str(b)
            else:
                question = f"A canoe race had {a + b} entrants. Then {c} joined and {b} withdrew. How many are still entered? Reply with a number."
                target = str(a + c)
        else:
            words = rng.sample(
                [
                    "amber",
                    "blue",
                    "gray",
                    "cream",
                    "gold",
                    "yellow",
                    "red",
                    "lilac",
                    "brown",
                ],
                4,
            )
            links = list(pairwise(words))
            rng.shuffle(links)
            if i % 4 == 1:
                question = (
                    " ".join(
                        f"The {u} kite flies higher than the {v} kite."
                        for u, v in links
                    )
                    + " Which kite is highest? Give only the color."
                )
                target = words[0]
            else:
                question = (
                    " ".join(
                        f"The {v} rope is shorter than the {u} rope." for u, v in links
                    )
                    + " Which rope is shortest? Give only the color."
                )
                target = words[-1]
        rows.append(Problem(uid, "reason", question, target))
        item, key, other, decoy = [name() for _ in range(4)]
        start, record, ask = [
            (
                f"{item} is treated at {key} Clinic.",
                "{} Clinic has {} beds.",
                f"How many beds does the clinic treating {item} have?",
            ),
            (
                f"The {item} valley is crossed by the {key} river.",
                "The {} river is {} kilometers long.",
                f"What is the length in kilometers of the river crossing the {item} valley?",
            ),
            (
                f"The {item} medal was awarded to {key}.",
                "{} earned {} points.",
                f"How many points did the winner of the {item} medal earn?",
            ),
            (
                f"Cargo {item} travels by train {key}.",
                "Train {} consists of {} cars.",
                f"How many cars make up the train carrying cargo {item}?",
            ),
        ][(i // 2) % 4]
        x, y, z = rng.sample(range(100, 997), 3)
        order = [0, 1, 2]
        rng.shuffle(order)
        for label, subject, value in [
            ("supplied", key, x),
            ("changed", key, y),
            ("missing", other, x),
            ("omitted", None, None),
        ]:
            facts = [
                start,
                record.format(subject, value) if subject else "",
                record.format(decoy, z),
            ]
            evidence = " ".join(facts[j] for j in order if facts[j])
            text = f"{evidence}\n{ask} Give the number or UNKNOWN."
            rows.append(
                Problem(uid, label, text, str(value) if subject == key else "UNKNOWN")
            )
        if i % 2 == 0:
            event, place, alt = name(), name(), name()
            year = rng.randrange(1830, 2000)
            age = rng.randrange(11, 79)
            first = f"The {event} collection was donated to {place} Gallery in {year}."
            second = f"{place} Gallery was established in {year - age}."
            question = f"How many years after its establishment did the gallery receive the {event} collection?"
            hint = "Which gallery name should you look up to find its founding year?"
            docs.extend(
                [first, second, f"{alt} Gallery was established in {year - age - 3}."]
            )
            queries.append((uid, question, first, second, hint, age))
    rng.shuffle(docs)
    return rows, queries, docs


def main(args):
    out = ROOT / "audit" / (args.label + ".json")
    if out.exists():
        raise FileExistsError("Use a unique label")
    engine = Core(args.model) if args.model else Student(kernels=False, direct=True)
    language = packed(engine.tok, "test", 128)[64:].to("cuda")
    checks = instructions(12092)
    outputs = generate(
        engine,
        [
            ("Follow the instruction exactly. Give only the answer.", q)
            for q, _ in checks
        ],
    )
    ok = [
        done and text == gold
        for (_, gold), (text, _, done) in zip(checks, outputs, strict=True)
    ]
    evaluate(engine, audit_inputs(), language, out)
    data = json.loads(out.read_text())
    data["summary"]["search_cases"] = 128
    by_kind = {(r["kind"], r["uid"]): r["correct"] for r in data["rows"]}
    complete = sum(
        all(
            by_kind[k, f"audit-{i}"]
            for k in ["supplied", "changed", "missing", "omitted"]
        )
        for i in range(256)
    )
    data.update(
        instructions=ok,
        complete=complete,
        language_digest=hashlib.sha256(language.cpu().numpy().tobytes()).hexdigest(),
    )
    out.write_text(json.dumps(data, indent=2))
    print("All four", complete, "instruction", sum(ok), flush=True)


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--model", type=Path)
    with torch.no_grad():
        main(p.parse_args())
