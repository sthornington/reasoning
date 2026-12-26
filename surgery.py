"""Reversible, physically narrowed Ministral FFNs and block-output self-distillation."""

import argparse
import itertools
import json
import random
import time
from collections import Counter
from pathlib import Path

from infer import Student
from pilot import SYSTEM, Attempt
from tasks import Search, make_tasks, normalize


def calibration(seed=479):
    # No questions from the pilot. Only these sequences affect the selected weights.
    rng = random.Random(seed)
    items = []
    for i in range(48):
        a, b, c = rng.sample(range(10, 99), 3)
        word = rng.choice(["blue", "copper", "silver", "green", "ochre"])
        items.append(
            [
                f"A clerk stored {a} crates, then another {b}. The total is {a + b} crates.",
                f"Find the maintenance log for bay {b}. Query: bay {b} maintenance. Record: cycle {c}. Answer: {c}.",
                f"The {word} tag belongs to rack {a}. Box {b} sits in rack {a}. Its tag is {word}.",
                f"Entry {c} has no schedule. Asked for a date, the archivist replies UNKNOWN and requests the missing document.",
                f"Only carts assigned a ticket may enter. Cart {b} has a ticket. This condition allows cart {b} to enter.",
                f"On a quiet afternoon a worker noticed a {word} mark near the hinge. The worker called for a replacement and finished the repair.",
            ][i % 6]
        )
    return "\n".join(items)


def cases(tasks):
    # Short exact-answer tasks, plus query writing with the first lookup fixed.
    rng = random.Random(814)
    for i in range(32):
        a, b, c = rng.sample(range(2, 17), 3)
        yield (
            "arithmetic",
            str(i),
            (
                SYSTEM,
                f"Each of {a} bags holds {b} marbles. After using {c if a * b > c else 1} marbles, how many are left in total? Reply with an integer.",
            ),
            str(a * b - (c if a * b > c else 1)),
        )
        order = rng.sample("KLMNRSTV", 4)
        links = [f"{x} is earlier than {y}." for x, y in itertools.pairwise(order)]
        rng.shuffle(links)
        index = rng.randrange(4)
        yield (
            "ordering",
            str(i),
            (
                SYSTEM,
                " ".join(links)
                + " Which letter comes "
                + ["first", "second", "third", "last"][index]
                + " chronologically? Reply with the letter only.",
            ),
            order[index],
        )
    for task in [t for t in tasks if t.domain == "fiction"][:32]:
        for label, gold in [
            ("supplied", task.answers[0]),
            ("changed", task.changed_answer),
            ("missing", "UNKNOWN"),
        ]:
            docs = (
                task.changed
                if label == "changed"
                else task.evidence[:1]
                if label == "missing"
                else task.evidence
            )
            yield label, task.uid, Attempt(task, label, list(docs)).prompt(), gold
        query = Attempt(
            task,
            "staged",
            list(task.evidence[:1]),
            queries=[task.evidence[0].split(" — ")[1].split(" by ")[0]],
        )
        yield "lookup", task.uid, query.prompt(), task.evidence[1]
    for country, capital in zip(
        [
            "Peru",
            "Sweden",
            "Egypt",
            "Spain",
            "Portugal",
            "Austria",
            "Germany",
            "Canada",
            "Japan",
            "Greece",
            "India",
            "Kenya",
            "Poland",
            "Italy",
            "France",
            "Hungary",
        ],
        [
            "Lima",
            "Stockholm",
            "Cairo",
            "Madrid",
            "Lisbon",
            "Vienna",
            "Berlin",
            "Ottawa",
            "Tokyo",
            "Athens",
            "New Delhi",
            "Nairobi",
            "Warsaw",
            "Rome",
            "Paris",
            "Budapest",
        ],
        strict=True,
    ):
        yield "recall", country, (SYSTEM, f"What is the capital of {country}?"), capital


def columns(x, weight, width, rule, seed):
    import torch

    if rule == "random":
        return (
            torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(seed))[
                :width
            ]
            .sort()
            .values.to(x.device)
        )
    if rule != "activity":
        raise ValueError(rule)
    # Mean squared contribution of each post-gate scalar times its output vector.
    score = x.float().square().mean(0) * weight.float().square().sum(0)
    return torch.topk(score, width).indices.sort().values


def project(x, weight, keep, recover, damping=0.1):
    """Regress the removed contribution onto the retained hidden features."""
    import torch

    slim = weight.index_select(1, keep)
    if not recover:
        return slim
    x = x.float()
    retained = x.index_select(1, keep)
    residual = x @ weight.float().T - retained @ slim.float().T
    gram = retained @ retained.T
    gram.diagonal().add_(damping * gram.diagonal().mean().clamp_min(1e-6))
    coeff = torch.linalg.solve(gram, residual)
    return (slim.float() + coeff.T @ retained).to(weight.dtype)


def apply(layers, originals, activations, width, rule, recover, seed=901):
    import torch

    for i, (layer, original, x) in enumerate(
        zip(layers, originals, activations, strict=True)
    ):
        mlp = layer.mlp
        down = original["down_proj"]
        keep = columns(x, down, width, rule, seed + i)
        for name, w in original.items():
            mat = (
                project(x, w, keep, recover)
                if name == "down_proj"
                else w.index_select(0, keep)
            )
            linear = getattr(mlp, name)
            linear.weight = torch.nn.Parameter(mat, requires_grad=False)
            linear.out_features, linear.in_features = mat.shape
        mlp.intermediate_size = width


def evaluate(engine, probes, search, language, output):
    import torch

    result = []
    start = time.monotonic()
    for j in range(0, len(probes), 16):
        batch = probes[j : j + 16]
        answers = engine.generate([r[2] for r in batch], 16)
        for (domain, uid, _, gold), (text, length, done) in zip(
            batch, answers, strict=True
        ):
            if domain == "lookup":
                correct = done and search.ids[gold] in search.query(text, 2)
            else:
                correct = (
                    done
                    and bool(normalize(text))
                    and normalize(text) == normalize(gold)
                )
            result.append(
                {
                    "domain": domain,
                    "uid": uid,
                    "answer": text,
                    "correct": correct,
                    "truncated": not done,
                    "tokens": length,
                }
            )
    elapsed = time.monotonic() - start
    nll = []
    for block in language:
        logits = (
            engine.model(input_ids=block[None, :], use_cache=False)
            .logits[0, :-1]
            .float()
        )
        nll.append(torch.nn.functional.cross_entropy(logits, block[1:]).item())
        del logits
    n = sum(p.numel() for p in engine.model.model.language_model.parameters())
    if (
        engine.model.lm_head.weight
        is not engine.model.model.language_model.embed_tokens.weight
    ):
        n += engine.model.lm_head.weight.numel()
    counts = Counter(r["domain"] for r in result if r["correct"])
    summary = {
        "variant": output.stem,
        "text_parameters": n,
        "nll": sum(nll) / len(nll),
        "correct": sum(counts.values()),
        "scores": dict(counts),
        "truncated": sum(r["truncated"] for r in result),
        "generation_seconds": round(elapsed, 2),
    }
    output.write_text(json.dumps({"summary": summary, "outcomes": result}, indent=2))
    print(json.dumps(summary), flush=True)


def export(engine, directory, width):
    """Save only the text model. Check parameters and logits after a clean reload."""
    import copy

    import torch
    from transformers import AutoModelForCausalLM

    cfg = copy.deepcopy(engine.model.config.text_config)
    cfg.intermediate_size = width
    # The 8B and 14B checkpoints store two distinct matrices. The multimodal
    # wrapper's default flag can disagree with what was actually loaded.
    cfg.tie_word_embeddings = (
        engine.model.lm_head.weight
        is engine.model.model.language_model.embed_tokens.weight
    )
    with torch.device("meta"):
        wrapped = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    wrapped.model = engine.model.model.language_model
    wrapped.lm_head = engine.model.lm_head
    wrapped.eval()
    wrapped.save_pretrained(directory)
    engine.tok.save_pretrained(directory)
    new = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.bfloat16, use_kernels=False, attn_implementation="sdpa"
    ).eval()
    new_state = new.state_dict()
    for key, v in wrapped.state_dict().items():
        if not torch.equal(v.cpu(), new_state[key]):
            raise RuntimeError(f"Export differs at {key}")
    del new_state
    device = wrapped.lm_head.weight.device
    new.to(device)
    ids = engine.tok("The sun rose over the", return_tensors="pt").input_ids.to(device)
    before = wrapped(input_ids=ids, use_cache=False).logits
    after = new(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(before, after)
    print(
        "Reload verified for logits and all parameters",
        new.num_parameters(),
        "weight file bytes",
        sum(p.stat().st_size for p in directory.glob("*.safetensors")),
        flush=True,
    )


def main():
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("student", "middle", "dense"), default="student")
    p.add_argument("--out", type=Path, default=Path(".local/surgery"))
    p.add_argument("--export", action="store_true")
    p.add_argument("--localize", action="store_true")
    p.add_argument("--cuts", type=float, nargs="+", default=[0.125, 0.25])
    p.add_argument("--seed", type=int, default=479)
    args = p.parse_args()
    out = args.out / args.role
    out.mkdir(parents=True, exist_ok=True)
    tasks, docs = make_tasks()
    search = Search(docs)
    probes = list(cases(tasks))
    print("Probe counts", Counter(a[0] for a in probes), flush=True)
    engine = Student(kernels=True, role=args.role)
    model = engine.model.model.language_model
    layers = model.layers
    originals = [
        {
            name: getattr(layer.mlp, name).weight.detach()
            for name in ("gate_proj", "up_proj", "down_proj")
        }
        for layer in layers
    ]
    full = originals[0]["gate_proj"].shape[0]

    def encode(text):
        return engine.tok(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to("cuda")

    text = "\n".join(t.evidence[0] for t in tasks if t.domain == "real")
    language = encode(text)[0, :2048].reshape(8, 256)
    acts = []

    def record(module, inputs):
        acts.append(inputs[0][0].detach().clone())

    with torch.no_grad():
        if args.localize:
            from localize import run_probe

            run_probe(engine, out / "localization")
        hooks = [
            layer.mlp.down_proj.register_forward_pre_hook(record) for layer in layers
        ]
        model(input_ids=encode(calibration(args.seed))[:, :1024], use_cache=False)
        for h in hooks:
            h.remove()
        assert len(acts) == len(layers)
        print("Calibration", len(acts), acts[0].shape, flush=True)
        evaluate(engine, probes, search, language, out / "original.json")
        for fraction in args.cuts:
            if not 0 < fraction < 1:
                raise ValueError("A cut must be a fraction strictly between 0 and 1")
            width = int(full * (1 - fraction))
            for rule, recover in (
                ("random", False),
                ("random", True),
                ("activity", False),
                ("activity", True),
            ):
                apply(layers, originals, acts, width, rule, recover, args.seed + 422)
                label = f"{rule}-{width}" + ("-refit" if recover else "")
                evaluate(engine, probes, search, language, out / f"{label}.json")
        if args.export:
            engine.set_kernels(False)
            export(engine, out / f"text-{width}-refit", width)


if __name__ == "__main__":
    main()
