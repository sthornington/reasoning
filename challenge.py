"""Fresh paired stress test and reversible transfer of attention updates."""

import argparse
import random
from itertools import pairwise

from core_fit import layers_of
from skills_probe import LAB, Case, evaluate, load_engine


def challenge(n=64):
    rng = random.Random(3110281)
    rows = []
    factors = rng.sample([(a, b) for a in range(16, 26) for b in range(5, 13)], n)
    for i, (a, b) in enumerate(factors):

        def add(kind, word, template, changes, i=i):
            for j, (item, answer) in enumerate(changes):
                prompt = template.format(item) + f" Give only the {word}."
                rows.append(Case(f"stress-{kind}-{i}-{j}", kind, prompt, str(answer)))

        z = rng.randrange(3, 46)
        add(
            "rate",
            "integer",
            f"A garage has {b} floors with {a} parking spots on each floor. If {{}} spots are taken, how many are available?",
            [(v, a * b - v) for v in (z, z + 1)],
        )
        y = rng.randrange(1870, 1999)
        m = rng.randrange(1, 13)
        d = rng.randrange(2, 29)
        gap = rng.randrange(14, 66)
        add(
            "anniversary",
            "integer",
            f"A lease began on {y}-{m:02}-{d:02}. How many full years had elapsed as of {y + gap}-{m:02}-{{}}?",
            [(f"{d - 1:02}", gap - 1), (f"{d:02}", gap)],
        )
        animals = rng.sample(
            [
                "fox",
                "dog",
                "cat",
                "lion",
                "tiger",
                "cow",
                "horse",
                "bear",
                "wolf",
                "deer",
                "mouse",
                "rabbit",
            ],
            5,
        )
        links = [
            (
                f"The {v} is slower than the {u}."
                if j % 2
                else f"The {u} is faster than the {v}."
            )
            for j, (u, v) in enumerate(pairwise(animals))
        ]
        rng.shuffle(links)
        p = rng.choice([1, 2])
        add(
            "rank",
            "animal name",
            " ".join(links) + " Which animal is the {} fastest?",
            [(["", "second", "third", "fourth"][v], animals[v]) for v in (p, p + 1)],
        )
        x = rng.randrange(121, 199)
        inc = rng.randrange(12, 46)
        other = x + inc + rng.choice([-1, 1]) * rng.randint(3, 41)
        add(
            "difference",
            "integer",
            f"One farm picked {other} apples. A second picked {x} and then picked {{}} more. How many more apples did the larger harvest have than the smaller one?",
            [(v, abs(x + v - other)) for v in (inc, inc + 1)],
        )
    assert len({row.prompt for row in rows}) == len(rows)
    return rows


def transplant():
    import torch

    base, learned = load_engine("core"), load_engine("from_nemotron")
    half = len(layers_of(base)) // 2
    weights = dict(base.model.named_parameters())
    originals, updates = {}, {}
    for k, param in learned.model.named_parameters():
        if not torch.equal(param, weights[k]):
            if not k.endswith((".self_attn.q_proj.weight", ".self_attn.v_proj.weight")):
                raise ValueError(f"Unexpected update in {k}")
            originals[k] = weights[k].detach().clone()
            updates[k] = param
    assert len(updates) == 4 * half == 52
    print("All changes localized to", len(updates), "matrices", flush=True)
    cases = challenge()
    out = LAB / "stress"
    with torch.inference_mode():
        results = {}
        for label, predicate in [
            ("core", lambda i, k: False),
            ("query", lambda i, k: ".q_proj." in k),
            ("value", lambda i, k: ".v_proj." in k),
            ("early", lambda i, k: i < half),
            ("late", lambda i, k: i >= half),
            ("from_nemotron", lambda i, k: True),
            ("restored", lambda i, k: False),
        ]:
            for k, w in updates.items():
                i = int(k.split(".")[2])
                weights[k].copy_(w if predicate(i, k) else originals[k])
            results[label] = evaluate(base, cases, out / f"{label}.json")
        assert results["core"] == results["restored"]
        print("Restored baseline answers", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", default="transplant")
    args = p.parse_args()
    if args.model == "transplant":
        transplant()
    elif args.model in ("mac", "mac_base"):
        from mac_core import server

        with (
            (LAB / args.model / "challenge.log").open("w") as log,
            server(
                LAB / args.model / "Core-3B-Q6_K.gguf",
                ".local/llama.cpp/build/bin/llama-server",
                slots=16,
                log=log,
            ) as engine,
        ):
            evaluate(engine, challenge(), LAB / "stress" / f"{args.model}.json")
    else:
        evaluate(
            load_engine(args.model), challenge(), LAB / "stress" / f"{args.model}.json"
        )
