"""Compare a frozen export, a full parent, or a same-width edit on held-out tasks."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from ask_core import Core
from core_calibration import ROOT, packed, path
from core_eval import evaluate, generate, problems
from core_fit import edit, get_grams, remember
from infer import Student


def instructions(seed=30817):
    rng = random.Random(seed)
    colors = [
        "white",
        "blue",
        "brown",
        "purple",
        "orange",
        "gray",
        "pink",
        "green",
        "red",
        "black",
    ]
    rows = []
    for i in range(128):
        a, b, c = rng.sample(colors, 3)
        x, y, z = rng.sample(range(10, 100), 3)
        rows.append(
            [
                (
                    f"Take the middle word of this list and capitalize it fully. List: {a}, {b}, {c}.",
                    b.upper(),
                ),
                (
                    f"Write the numbers {x}, {y}, {z} in reverse order, separated by slashes without spaces.",
                    f"{z}/{y}/{x}",
                ),
                (
                    f"Choose the word that is repeated. Give it once in lowercase. Words: {a}, {b}, {c}, {a if i % 8 == 2 else b}.",
                    a if i % 8 == 2 else b,
                ),
                (
                    f"Write the first letter of each word in the same order, with no spaces, in lowercase. Words: {a}, {b}, {c}.",
                    a[0] + b[0] + c[0],
                ),
            ][i % 4]
        )
    return rows


def run(args):
    import torch

    file = args.out / (args.label + ".json")
    if file.exists():
        raise FileExistsError("Choose a new evaluation label")
    if args.model:
        engine = Core(args.model)
    else:
        engine = Student(kernels=False, role=args.role, direct=True)
    if args.rule:
        if args.model or args.role != "student":
            raise ValueError("Only the original student can be edited")
        edit(
            engine,
            remember(engine),
            get_grams(engine, "student", 436, 256),
            args.width,
            args.rule,
            0.15,
            436,
            torch.load(path("student", 436, 256) / "sensitivity.pt", weights_only=True),
        )
    language = packed(engine.tok, "test", 64)
    digest = hashlib.sha256(language.numpy().tobytes()).hexdigest()
    rows = instructions()
    outputs = generate(
        engine,
        [("Follow the instruction exactly. Give only the answer.", q) for q, _ in rows],
        32,
    )
    passed = [
        done and text == gold
        for (_, gold), (text, _, done) in zip(rows, outputs, strict=True)
    ]
    print(
        "Instruction exact",
        sum(passed),
        "of",
        len(rows),
        "text digest",
        digest,
        flush=True,
    )
    evaluate(engine, problems("test", 256), language.to("cuda"), file)
    data = json.loads(file.read_text())
    data.update(instructions=passed, language_digest=digest, settings=vars(args))
    file.write_text(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--out", type=Path, default=ROOT / "validation")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--role", default="student", choices=["student", "middle", "dense"]
    )
    choice.add_argument("--model", type=Path)
    p.add_argument("--rule", choices=["random", "fisher", "mix", "energy"])
    p.add_argument("--width", type=int, default=8352)
    with torch.no_grad():
        run(p.parse_args())
