"""Collect post-gate second moments on varied prose and chat for weight-space fitting."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from download import MODELS
from infer import Student
from tasks import make_tasks

ROOT = Path(".local/core")
LENGTH = 256


def prose():
    # Stable split by full document. Remove the original pilot's evidence.
    tasks, docs = make_tasks()
    blocked = {item for t in tasks for item in t.evidence}
    return [
        d
        for d in docs
        if d not in blocked
        and not d.startswith(("Author registry —", "Book catalog —", "Review —"))
    ]


def split_text(split, seed=436):
    docs = prose()
    random.Random(6823).shuffle(docs)
    groups = {"test": docs[:400], "dev": docs[400:800], "fit": docs[800:]}
    candidates = groups[split]
    random.Random(seed).shuffle(candidates)
    return candidates


def chat(rng):
    def word():
        return "".join(
            rng.choice("bcdfghjklmnprstvw") + rng.choice("aeiou") for _ in range(3)
        ).title()

    while True:
        a, b, c = rng.sample(range(10, 99), 3)
        box, person, place, city = [word() for _ in range(4)]
        colour = rng.choice(["copper", "blue", "yellow", "silver", "orange"])
        options = [
            (
                f"In the ledger, {person} has {a} coins. They receive {b} more coins. How many now?",
                str(a + b),
            ),
            (
                f"Ticket {a} is for {place}. Ticket {b} is for {city}. Which city is printed on ticket {b}?",
                city,
            ),
            (
                f"A baker made {a + b} loaves and sold {a} today. How many remain?",
                str(b),
            ),
            (
                f"Package {box} belongs to {person}. The dispatch record has no city. Where was the package sent?",
                "UNKNOWN",
            ),
            (
                f"The village of {place} is east of {city}. Which village lies farther west?",
                city,
            ),
            (
                f"When did the {box} shipment arrive? Record: Warehouse {a} logged {box} at {b} minutes after noon. Return minutes only.",
                str(b),
            ),
            (
                f"Who owns the {colour} van? The {colour} van belongs to the firm {box}. The director is {person}.",
                box,
            ),
            (
                f"Find the population of the town where {person} was born. A biography states that {person} was born in {place}. Give only a useful search query.",
                f"{place} population",
            ),
            (
                f"The code for {box} is {b}. Where was it shipped? To request data give SEARCH followed by keywords.",
                f"SEARCH {box} shipping record",
            ),
            (
                f"Database card: The mayor of {city} is {person}. In this database, who is the mayor?",
                person,
            ),
            (
                f"Find the number of seats in {box} Theatre. No seating plan is available. Is a search needed?",
                "Yes",
            ),
            (
                f"Which object has code {a}? The code of the {colour} tray is {a}. The code of the large box is {c}.",
                f"{colour} tray",
            ),
        ]
        yield rng.choice(options)


def packed(tok, split, count, seed=436):
    import torch

    docs = iter(split_text(split, seed))
    sampler = chat(random.Random(seed))
    seqs = []
    for section, n in (
        [("prose", count * 3 // 4), ("chat", count - count * 3 // 4)]
        if split == "fit"
        else [("prose", count)]
    ):
        stream = []
        for _ in range(n):
            while len(stream) < LENGTH:
                if section == "prose":
                    stream.extend(
                        tok.encode(next(docs), add_special_tokens=False)
                        + [tok.eos_token_id]
                    )
                else:
                    prompt, gold = next(sampler)
                    rendered = tok.apply_chat_template(
                        [
                            {
                                "role": "system",
                                "content": "Answer concisely using the evidence. If a required fact is missing, reply UNKNOWN. Return only the requested value.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    stream.extend(
                        tok.encode(
                            rendered + "[THINK][/THINK]Response: " + gold,
                            add_special_tokens=False,
                        )
                        + [tok.eos_token_id]
                    )
            seqs.append(stream[:LENGTH])
            del stream[:LENGTH]
    return torch.tensor(seqs)


def collect(engine, ids, out):
    import torch

    model = engine.model.model.language_model
    width = model.layers[0].mlp.down_proj.in_features
    start = time.monotonic()
    count = ids.numel()
    moments = [
        torch.zeros((width, width), device="cuda", dtype=torch.float32)
        for _ in model.layers
    ]

    def capture(i):
        def update(module, args):
            x = args[0].detach().reshape(-1, width)
            # Accumulate in FP32 using the same BF16 features seen in the forward pass.
            moments[i].add_(torch.mm(x.T, x, out_dtype=torch.float32))

        return update

    hooks = [
        layer.mlp.down_proj.register_forward_pre_hook(capture(i))
        for i, layer in enumerate(model.layers)
    ]
    try:
        for i, batch in enumerate(ids.split(16)):
            model(input_ids=batch.to("cuda"), use_cache=False)
            torch.cuda.synchronize()
            print(
                "batch",
                i + 1,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    finally:
        for hook in hooks:
            hook.remove()
    for i, gram in enumerate(moments):
        gram.div_(count)
        assert torch.isfinite(gram).all() and gram.diag().min() >= 0
        tmp = out / f"{i}.tmp"
        torch.save(gram.cpu(), tmp)
        tmp.replace(out / f"{i}.pt")
    print("Saved moments", round(time.monotonic() - start, 2), flush=True)


def path(role, seed, blocks):
    return ROOT / f"moments-{role}-{seed}-{blocks}"


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=436)
    p.add_argument("--blocks", type=int, default=256)
    p.add_argument("--role", choices=["student", "middle", "dense"], default="student")
    a = p.parse_args()
    out = path(a.role, a.seed, a.blocks)
    out.mkdir(exist_ok=True, parents=True)
    engine = Student(kernels=True, role=a.role)
    ids = packed(engine.tok, "fit", a.blocks, a.seed)
    meta = {
        "model": MODELS[a.role],
        "blocks": a.blocks,
        "seed": a.seed,
        "tokens": ids.numel(),
        "digest": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
    }
    print(meta, flush=True)
    with torch.no_grad():
        collect(engine, ids, out)
    (out / "complete.json").write_text(json.dumps(meta))
