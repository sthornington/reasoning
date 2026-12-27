"""Locate feed-forward precision effects on development counterfactuals."""

import math
import random
from contextlib import contextmanager

import bit_calibrate as b
import bit_export as e
import bit_tensors as t
import relay_study as rs
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint, host_snapshot
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from transfer import encode
from width_study import read

FIT = "depth_fit"
TEACHER = rs.path("teacher", FIT, "deliberating")
MARKER = b.BASE / "map.json"
SEED = 533901
EDITS = ("mapped", "random", "weak")
FIELDS = ("margin", "logp", "hits", "complete")


def panels():
    rows = rs.check(read(TEACHER), rs.path_for("teacher").name, FIT, "deliberating")
    qs = rs.panel(FIT)
    if len(rows) != 288 or any(
        not r["done"] or r["answer"] != q.gold for r, q in zip(rows, qs, strict=True)
    ):
        raise ValueError("Expected 288 verified teacher decisions")
    result = {"discovery": [], "replication": []}
    for i in range(32):
        for j, d in enumerate((2, 4, 6)):
            tri = qs[9 * i + 3 * j : 9 * i + 3 * j + 3]
            if (
                [q.uid for q in tri] != [f"{FIT}-{i}-{d}-{n}" for n in range(3)]
                or len({q.prefix for q in tri}) != 1
                or len({q.gold for q in tri}) != 3
                or sum(
                    len(set(chars)) > 1
                    for chars in zip(*(q.prompt for q in tri), strict=True)
                )
                != 1
            ):
                raise ValueError("Mismatched development trial")
            if i >= 12:
                result["replication"].extend(tri)
            elif j == i % 3:
                result["discovery"].extend(tri)
    return result


def spec():
    return {
        "models": digest(read(e.DONE)),
        "seed": SEED,
        "teacher": digest(read(TEACHER)),
        "protocol": rs.protocol(FIT),
        "split": digest(panels()),
        "version": 1,
    }


def batches(tok, qs):
    import torch

    for i in range(0, len(qs), 12):
        examples = [
            encode(tok, {"system": rs.DIRECT, "user": q.prompt, "gold": q.gold})
            for q in qs[i : i + 12]
        ]
        size = max(len(x) for x, y in examples)
        if any(
            len(y) != 2 or y[-1] != tok.eos_token_id or x[-4:] != [34, 35, 6566, 1058]
            for x, y in examples
        ):
            raise ValueError("Unexpected answer or prefix")
        ids = torch.tensor(
            [x + [tok.pad_token_id] * (size - len(x)) for x, y in examples],
            device="cuda",
        )
        ends = torch.tensor([len(x) - 1 for x, y in examples], device="cuda")
        gold = torch.tensor([y[0] for x, y in examples], device="cuda")
        yield ids, ends, gold


def margins(logits, labels):
    import torch

    choices = labels.view(-1, 3).repeat_interleave(3, dim=0)
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    margin = 1.5 * (correct - logits.gather(1, choices).mean(dim=1))
    logp = correct - torch.logsumexp(logits, dim=-1)
    hit = logits.argmax(dim=1) == labels
    return torch.stack(
        (margin.view(-1, 3).mean(1), logp.view(-1, 3).mean(1), hit.view(-1, 3).sum(1)),
        -1,
    )


def measure(engine, blocks):
    import torch

    parts = []
    for ids, ends, labels in blocks:
        h = backbone_of(engine)(input_ids=ids, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(
            h[torch.arange(len(ids), device=ids.device), ends]
        ).float()
        parts.append(margins(logits, labels))
    result = torch.cat(parts)
    return dict(
        zip(
            FIELDS,
            [
                result[:, 0].mean().item(),
                result[:, 1].mean().item(),
                int(result[:, 2].sum()),
                int((result[:, 2] == 3).sum()),
            ],
            strict=True,
        )
    )


def selections(singles):
    if len(singles) != 26 or not all(math.isfinite(v) for v in singles):
        raise ValueError("Expected the full depth sweep")
    return {
        "mapped": sorted(range(26), key=lambda i: -singles[i])[:4],
        "random": random.Random(SEED).sample(range(26), 4),
        "weak": sorted(range(26), key=lambda i: abs(singles[i]))[:4],
    }


@contextmanager
def replace(engine, high, indices, *, actual=False):
    from torch.nn.functional import linear

    hooks = []
    old = []

    def intervention(weight):
        def apply(module, args, result):
            return linear(args[0], weight)

        return apply

    try:
        for i in indices:
            module = layers_of(engine)[i].mlp.down_proj
            if module.bias is not None or module.weight.shape != high[i].shape:
                raise ValueError("Incompatible projection")
            if actual:
                old.append((module.weight, module.weight.clone()))
                module.weight.copy_(high[i])
            else:
                hooks.append(module.register_forward_hook(intervention(high[i])))
        yield
    finally:
        for h in hooks:
            h.remove()
        for w, copy in old:
            w.copy_(copy)


def experiment(engine, high):
    data = {k: list(batches(engine.tok, v)) for k, v in panels().items()}

    def eval_both():
        return {k: measure(engine, v) for k, v in data.items()}

    before = eval_both()
    effects = []
    for i in range(26):
        with replace(engine, high, [i]):
            m = measure(engine, data["discovery"])
        effects.append(m["margin"] - before["discovery"]["margin"])
        print("Layer", i, round(effects[-1], 5), flush=True)
    selected = selections(effects)
    joint = {}
    for k, indices in selected.items():
        with replace(engine, high, indices):
            joint[k] = eval_both()
        with replace(engine, high, indices, actual=True):
            if joint[k] != eval_both():
                raise ValueError("Intervention did not reproduce weight edit")
        print(k, indices, joint[k]["replication"], flush=True)
    if eval_both() != before:
        raise ValueError("Rollback changed model behavior")
    return {
        "effects": effects,
        "selected": selected,
        "scores": {"aligned": before, **joint},
    }


def verified(record):
    scores = record["scores"]
    if (
        record["spec"] != spec()
        or selections(record["effects"]) != record["selected"]
        or set(scores) != {"aligned", *EDITS}
    ):
        raise ValueError("Unverified precision map")
    for results in scores.values():
        if set(results) != {"discovery", "replication"}:
            raise ValueError("Incomplete precision data")
        for k, n in [("discovery", 36), ("replication", 180)]:
            s = results[k]
            if (
                set(s) != set(FIELDS)
                or not all(map(math.isfinite, s.values()))
                or s["logp"] > 0
                or not 0 <= 3 * s["complete"] <= s["hits"] <= n
                or s["hits"] > 2 * n // 3 + s["complete"]
            ):
                raise ValueError("Invalid decisions")
    return record


def run():
    import torch

    meta = spec()
    _, data = t.books()
    engine, fp = load_checked(b.SOURCE)
    params = dict(engine.model.named_parameters())
    if (
        fp != b.spec()["source"]
        or set(params) != set(t.native_names().values())
        or engine.model.lm_head.weight is not backbone_of(engine).embed_tokens.weight
    ):
        raise ValueError("Unexpected native model")
    original = host_snapshot(engine.model)
    high = []
    with torch.inference_mode():
        try:
            for key, name in t.native_names().items():
                t.verify_native(data["native"][key], original[name])
                if key.endswith("_norm.weight"):
                    continue
                low = t.decode(data["aligned"][key], "cuda")
                params[name].copy_(low)
                if ".ffn_down." in key:
                    high.append(t.decode(data["upper"][key], "cuda"))
                    print("Decoded", len(high), flush=True)
            start = fingerprint(engine.model)
            result = experiment(engine, high)
            if fingerprint(engine.model) != start or start == fp:
                raise ValueError("Invalid low-bit rollback")
        finally:
            for name, w in params.items():
                w.copy_(original[name])
        if fingerprint(engine.model) != fp:
            raise ValueError("Invalid native rollback")
    write(MARKER, verified({"spec": meta, **result}))
    print("Validated", len(high), "interventions and both rollbacks", flush=True)


def job():
    from campaign import Work

    return Work(
        "precision-map", MARKER, ("./torch-run", "bit_map.py"), (e.DONE, TEACHER)
    )


if __name__ == "__main__":
    run()
