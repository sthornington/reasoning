"""Verify demonstrations for the small model. The teacher sees only the prompt."""

import argparse
import json
import random
from collections import Counter
from itertools import pairwise

from core_calibration import ROOT
from core_eval import LOOKUP, SYSTEM, generate, name
from infer import Student


def curriculum(n=1280):
    rng = random.Random(5991)
    used = set()
    for i in range(n):
        a, b, c = rng.sample(range(12, 65), 3)
        x, y, z = [name(rng, used) for _ in range(3)]
        letters = rng.sample(
            ["black", "white", "violet", "orange", "brown", "cyan", "purple", "silver"],
            4,
        )
        first, last = letters[0], letters[-1]
        bars = list(pairwise(letters))
        rng.shuffle(bars)
        priority = rng.choice([True, False])
        capital = rng.randrange(1880, 2010)
        types = [
            (
                "arithmetic",
                f"The morning shift began with {a + b} tickets. Workers printed {c} more and then used {b} tickets. How many are left? Answer with the number.",
                str(a + c),
            ),
            (
                "order",
                " ".join(f"The {u} file is newer than the {v} file." for u, v in bars)
                + (" Which file is oldest?" if priority else " Which file is newest?")
                + " Give just its color.",
                last if priority else first,
            ),
            (
                "arithmetic",
                f"An orchard has {a + b} trees. {a} trees are removed and {c} are planted. What is the new number of trees? Return only an integer.",
                str(b + c),
            ),
            (
                "order",
                " ".join(f"The {v} box is lighter than the {u} box." for u, v in bars)
                + (
                    " Which is the heaviest box?"
                    if priority
                    else " Which is the lightest box?"
                )
                + " Give just the color.",
                first if priority else last,
            ),
            (
                "lookup",
                f"{x} was painted at the {y} studio in {capital}. To find how long this studio had been open, which studio name is the next lookup key?",
                y,
            ),
            (
                "record",
                f"Painting {x} is stored in {y} Museum. The museum {z} was founded in {capital}. {y} Museum was founded in {capital - a}. When was the museum storing {x} founded? Reply with the year or UNKNOWN.",
                str(capital - a),
            ),
            (
                "missing",
                f"{y} Airport serves {x}. Another airport, {z}, has {a} runways. How many runways does the airport serving {x} have? Give the number or UNKNOWN.",
                "UNKNOWN",
            ),
            (
                "duration",
                f"The {x} theater hosted {y} in {capital}. It opened in {capital - b}. Another theater opened in {capital - a}. How many years after opening did {x} host {y}? Give a number or UNKNOWN.",
                str(b),
            ),
            (
                "record",
                f"The {x} line terminates at {y}. Station {z} has {a} platforms. Station {y} has {b} platforms. How many platforms are at the terminus of {x}? Answer with the number or UNKNOWN.",
                str(b),
            ),
            (
                "arithmetic",
                f"A savings jar contained {a + c} dollars. I spent {c} then added {b}. What is the balance? Reply with one integer.",
                str(a + b),
            ),
        ]
        kind, prompt, answer = types[i % len(types)]
        yield {
            "uid": f"fit-{i}",
            "kind": kind,
            "system": LOOKUP if kind == "lookup" else SYSTEM,
            "user": prompt,
            "gold": answer,
        }


def main(role, n):
    from transformers.utils import logging

    logging.set_verbosity_error()
    directory = ROOT / "teachers"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{role}-{n}.json"
    rows = sorted(curriculum(n), key=lambda r: (r["kind"], len(r["user"])))
    engine = Student(kernels=True, role=role, direct=True)
    for j in range(0, len(rows), 128):
        group = rows[j : j + 128]
        answers = generate(engine, [(r["system"], r["user"]) for r in group], limit=16)
        for row, (text, count, done) in zip(group, answers, strict=True):
            # Keep a canonical target only after a finished, literal exact match.
            row.update(
                verified=bool(done and text == row["gold"]),
                truncated=not done,
                tokens=count,
            )
        print(
            j + len(group),
            "verified",
            sum(x.get("verified", False) for x in rows),
            flush=True,
        )
    print("Accepted", Counter(r["kind"] for r in rows if r["verified"]), flush=True)
    print("Proposed", Counter(r["kind"] for r in rows), flush=True)
    output.write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("student", "middle", "dense"))
    p.add_argument("--n", type=int, default=1280)
    args = p.parse_args()
    main(args.role, args.n)
