"""Measure each MLP's effect on actual answer tokens with temporary interventions."""

import argparse
import json
import statistics
from pathlib import Path

from localize import FACTS, examples


def prompts(discovery):
    """Reuse the exploratory geography split. No multiple choice in the prompt."""
    cities = dict(s.split(" ", 1) for s in FACTS.splitlines())
    countries = list(dict.fromkeys(r[1] for r in examples(discovery)))
    for i, country in enumerate(countries):
        city = cities[country]
        foil = cities[countries[(i + 1) % len(countries)]]
        question = (
            f"The capital of {country} is"
            if discovery
            else f"The capital city of {country} is"
        )
        for task, record, expected, alternative in (
            ("recall", f"{country} is in the atlas.", city, foil),
            ("supplied", f"{country} has capital {city}.", city, foil),
            ("changed", f"{country} has capital {foil}.", foil, city),
        ):
            yield (
                task,
                country,
                f"Atlas entry: {record}\nAccording to this atlas, {question}",
                expected,
                alternative,
            )
        # Copying a known clue into a query is one part of search. No retrieval here.
        yield (
            "copy",
            country,
            f"City: London\nSearch query: London train station\nCity: {city}\nSearch query:",
            city,
            foil,
        )
        a = 12 + i + (0 if discovery else len(countries))
        b = 3 + i % 6
        yield (
            "addition",
            country,
            f"10 + 5 = 15\n{a} + {b} =",
            str(a + b),
            str(a + b + 1),
        )


def divergence(tok, prompt, target, alternative):
    """Compare the first differing token, conditioning only on the shared prefix."""

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    prefix = encode(prompt)
    a, b = [encode(prompt + " " + s) for s in (target, alternative)]
    if any(seq[: len(prefix)] != prefix for seq in [a, b]):
        raise ValueError("Token merges across answer boundary")
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return a[:i], left, right, i - len(prefix)
    raise ValueError("One alternative is a prefix of the other")


def effects(original, modified):
    changes = {}
    for a, b in zip(original, modified, strict=True):
        if (a["task"], a["uid"]) != (b["task"], b["uid"]):
            raise ValueError("Different examples")
        changes.setdefault(a["task"], []).append(a["margin"] - b["margin"])
    drop = {task: statistics.mean(values) for task, values in changes.items()}
    cost = statistics.mean(
        abs(x) for task, values in changes.items() if task != "recall" for x in values
    )
    return {
        "score": drop["recall"] - cost,
        "mean_absolute_control_change": cost,
        "drops": drop,
    }


def measure(engine, discovery=None, *, items=None):
    import torch

    model = engine.model.model.language_model
    device = engine.model.lm_head.weight.device
    if items is None:
        if discovery is None:
            raise ValueError("Choose a split or pass explicit prompts")
        items = list(prompts(discovery))
    ids, expected, other, shared = zip(
        *(divergence(engine.tok, prompt, a, b) for _, _, prompt, a, b in items),
        strict=True,
    )
    batch = engine.tok.pad(
        {"input_ids": list(ids)}, padding=True, return_tensors="pt"
    ).to(device)
    mask = batch.attention_mask
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    assert mask[:, -1].all()
    indices = torch.tensor([expected, other], device=device).T

    def evaluate(layer=None, scale=1.0):
        handle = None
        if layer is not None:
            handle = model.layers[layer].mlp.register_forward_hook(
                lambda module, args, result: result * scale
            )
        try:
            hidden = model(
                **batch, position_ids=positions, use_cache=False
            ).last_hidden_state[:, -1]
            logits = engine.model.lm_head(hidden).float()
            margins = logits.gather(1, indices)
            if not torch.isfinite(margins).all():
                raise RuntimeError("Non-finite logits")
            gaps = (margins[:, 0] - margins[:, 1]).tolist()
            top = (logits.argmax(-1) == indices[:, 0]).tolist()
        finally:
            if handle is not None:
                handle.remove()
        return [
            {"task": t, "uid": c, "margin": m, "top": hit, "shared": k}
            for (t, c, *_), m, hit, k in zip(items, gaps, top, shared, strict=True)
        ]

    return evaluate


def summary(rows):
    report = {}
    for task in dict.fromkeys(r["task"] for r in rows):
        part = [r for r in rows if r["task"] == task]
        report[task] = {
            "positive": sum(r["margin"] > 0 for r in part),
            "top": sum(r["top"] for r in part),
            "mean_gap": round(statistics.mean(r["margin"] for r in part), 3),
            "shared": sum(r["shared"] > 0 for r in part),
        }
    return report


def run(engine, out):
    out.mkdir(exist_ok=True, parents=True)
    scan = measure(engine, True)
    baseline = scan()
    print("Discovery", summary(baseline), flush=True)
    layers = {}
    for i in range(len(engine.model.model.language_model.layers)):
        changed = scan(i, 0)
        layers[i] = dict(**effects(baseline, changed), rows=changed)
    if scan() != baseline:
        raise RuntimeError("Failed to restore discovery margins")
    order = sorted(layers, key=lambda i: layers[i]["score"], reverse=True)
    selected = order[0]
    controls = order[len(order) // 2 - 1 : len(order) // 2 + 2]
    print("Selected layer", selected, "median controls", controls, flush=True)
    (out / "selection.json").write_text(
        json.dumps({"baseline": baseline, "layers": layers, "order": order})
    )
    # Freeze the intervention and controls before evaluating other countries.
    check = measure(engine, False)
    results = {
        "original": check(),
        "half": check(selected, 0.5),
        "muted": check(selected, 0),
    }
    for i in controls:
        results[f"control-{i}"] = check(i, 0)
    results["restored"] = check()
    if results["restored"] != results["original"]:
        raise RuntimeError("Failed to restore test margins")
    (out / "heldout.json").write_text(json.dumps(results))
    for name, rows in results.items():
        delta = effects(results["original"], rows)
        print(name, f"score {delta['score']:.3f}", summary(rows), flush=True)


if __name__ == "__main__":
    import torch

    from infer import Student

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--role", choices=("student", "middle", "dense"), default="student"
    )
    parser.add_argument("--out", type=Path, default=Path(".local/layer_probe"))
    args = parser.parse_args()
    engine = Student(kernels=True, role=args.role)
    with torch.inference_mode():
        run(engine, args.out / args.role)
