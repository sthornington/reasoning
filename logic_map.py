"""Localize discrimination between relevant and irrelevant single-letter changes."""

import math
import random
from contextlib import contextmanager
from statistics import mean

import logic_groups as g
import trace_width as w
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import encode
from width_study import read

MODELS = {"parent": w.PARENT, "small": w.name("mixed_3072")}
SITES = tuple(range(26))
MARKER = g.BASE / "sites.json"
SEED = 861231
PARTS = ("attention", "mlp")
PANELS = ("map", "rep")


def spec():
    return {
        "models": {
            k: read(LAB / name / "export.json")["digest"] for k, name in MODELS.items()
        },
        "panels": {k: g.identity(k) for k in PANELS},
        "sites": list(SITES),
        "parts": list(PARTS),
        "seed": SEED,
        "version": 1,
    }


def batches(tok, split, device="cuda"):
    import torch

    rows = g.panel(split)
    for start in range(0, len(rows), 12):
        examples = [
            encode(tok, {"user": q.prompt, "system": g.DIRECT, "gold": q.gold})
            for q in rows[start : start + 12]
        ]
        width = max(len(x) for x, y in examples)
        if any(
            x[-4:] != [34, 35, 6566, 1058] or len(y) != 2 or y[-1] != tok.eos_token_id
            for x, y in examples
        ):
            raise ValueError("Invalid response layout")
        labels = []
        for j in range(0, len(examples), 4):
            for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
                if (
                    sum(
                        u != v
                        for u, v in zip(
                            examples[j + a][0], examples[j + b][0], strict=True
                        )
                    )
                    != 1
                ):
                    raise ValueError("Multi-token condition")
            left, right, control, repeat = [y[0] for x, y in examples[j : j + 4]]
            if len({left, right, control}) != 3 or control != repeat:
                raise ValueError("Missing control")
            labels.extend([[left, right], [right, left]] * 2)
        yield (
            torch.tensor(
                [x + [tok.pad_token_id] * (width - len(x)) for x, y in examples],
                device=device,
            ),
            torch.tensor([len(x) - 1 for x, y in examples], device=device),
            torch.tensor(labels, device=device),
        )


def module(layer, kind):
    if kind not in PARTS:
        raise ValueError("Unknown logic site")
    return layer.self_attn.o_proj if kind == "attention" else layer.mlp.down_proj


@contextmanager
def activation_swap(engine, batch, kind, index):
    import torch

    _, ends, _ = batch
    rows = torch.arange(len(ends), device=ends.device)

    def hook(projection, args, output):
        values = output.clone()
        values[rows, ends] = output[rows ^ 1, ends]
        return values

    handle = module(layers_of(engine)[index], kind).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def readout(engine, batch):
    import torch

    tokens, ends, labels = batch
    h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    logits = (
        engine.model.lm_head(h[torch.arange(len(ends), device=ends.device), ends])
        .float()
        .gather(1, labels)
    )
    return (logits[:, 0] - logits[:, 1]).reshape(-1, 2, 2).mean(-1)


def measure(engine, tok, split):
    import torch

    result = {p: [] for p in PARTS}
    for sample in batches(tok, split):
        base = readout(engine, sample)
        for part in PARTS:
            values = []
            for i in SITES:
                with activation_swap(engine, sample, part, i):
                    values.append(base - readout(engine, sample))
            result[part].extend(torch.stack(values, 1).tolist())
        if not torch.equal(base, readout(engine, sample)):
            raise ValueError("Unstable rollback")
    return result


def effects(groups, sites):
    return [mean(row[i][0] - row[i][1] for i in sites) for row in groups]


def choose(discovery):
    # Choose the attention outputs once, on the larger student alone.
    scores = [mean(effects(discovery, [i])) for i in SITES]
    top = sorted(SITES, key=lambda i: -scores[i])[:4]
    remaining = [i for i in SITES if i not in top]
    weak = sorted(remaining, key=lambda i: abs(scores[i]))[:4]
    control = random.Random(SEED).sample([i for i in remaining if i not in weak], 4)
    return {"mapped": top, "weak": weak, "random": control}


def validate(record):
    data = record["data"]
    if (
        record["spec"] != spec()
        or record["digest"] != digest(data)
        or set(data) != set(MODELS)
        or record["sites"] != choose(data["parent"]["map"]["attention"])
    ):
        raise ValueError("Changed intervention source")
    for model in data.values():
        if set(model) != set(PANELS):
            raise ValueError("Incomplete panels")
        for split, groups in model.items():
            if set(groups) != set(PARTS):
                raise ValueError("Incomplete parts")
            for results in groups.values():
                if len(results) * 4 != len(g.panel(split)) or any(
                    len(row) != len(SITES)
                    or any(len(v) != 2 or not all(map(math.isfinite, v)) for v in row)
                    for row in results
                ):
                    raise ValueError("Bad causal map")
    return record


def run():
    import torch

    meta = spec()
    data = {}
    with torch.inference_mode():
        for role, name in MODELS.items():
            engine, fp = load_checked(name)
            if len(layers_of(engine)) != 26 or fp != meta["models"][role]:
                raise ValueError("Wrong student")
            data[role] = {}
            for split in PANELS:
                data[role][split] = measure(engine, engine.tok, split)
                if (role, split) == ("parent", "map"):
                    sites = choose(data[role][split]["attention"])
                print(role, split, sites, flush=True)
            if fingerprint(engine.model) != fp:
                raise ValueError("Weight change in activation survey")
            del engine
    write(
        MARKER,
        validate({"spec": meta, "data": data, "digest": digest(data), "sites": sites}),
    )


def job():
    from campaign import Work

    return Work(
        "logic-map",
        MARKER,
        ("./torch-run", "logic_map.py"),
        tuple(LAB / name / "export.json" for name in MODELS.values()),
    )


if __name__ == "__main__":
    run()
