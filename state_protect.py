"""Refit a fixed-rank input factor while protecting sampled decision activations."""

import argparse
import math
import random
from statistics import mean

import gate_width as width
import state_gate as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, e = h.s, h.e
ROOT = h.ROOT / "protected"
LR = 0.0015
SEED = 930457
STEPS = 24
INITIAL = {
    "guard-strong": "Mapped, protected",
    "guard-open": "Mapped, open",
    "guard-random": "Random, protected",
    "guard-quiet": "Quiet, protected",
}
REPEAT = {
    "guard-near": "Neighbor, protected",
    "repeat-strong": "Mapped, second draw",
    "repeat-near": "Neighbor, second draw",
    "repeat-open": "Open, second draw",
    "repeat-random": "Random, second draw",
}
FILES = {**INITIAL, **REPEAT}
SECOND = 531491


def seed(k):
    marker(k)
    return SECOND if k.startswith("repeat-") else SEED


def marker(k):
    if k not in FILES:
        raise ValueError("Unknown gate fit")
    return ROOT / k / "fit.json"


def path(k):
    return marker(k).with_name("down.gguf")


def lessons(draw=SEED):
    # Pair verified actions on the original source, never on development replays.
    scores = e.verify("teacher", "deliberating")
    paths = read(e.marker("teacher", "deliberating"))["rows"]
    commands = {}
    for q, record, ok in zip(e.questions(), paths, scores, strict=True):
        if q["need"] not in ("both", "web") or not ok["minimal"]:
            continue
        kind, value, _ = record["actions"][0]
        if kind != e.NEEDS[q["need"]][0] or value != e.keys(q)[kind]:
            raise ValueError("Wrong teacher command")
        commands[q["name"], q["above"], kind] = (
            q["q"],
            ("WEB " if kind == "web" else "FACT ") + value,
        )
    if len(commands) != 48:
        raise ValueError("Incomplete teacher actions")
    rng = random.Random(draw)
    names = list(e.task.TOPICS)
    steps = []
    for epoch in range(4):
        for above in (True, False):
            rng.shuffle(names)
            for start in range(0, len(names), 4):
                rows = []
                for i in (start, start + 2):
                    pair = names[i : i + 2]
                    third = names[(i + 3) % 12]
                    for name in pair:
                        for card in pair:
                            cards = [card, third]
                            if (epoch + i // 2) % 2:
                                cards.reverse()
                            question, gold = commands[
                                name, above, "web" if card == name else "facts"
                            ]
                            system, user = h.render(e.task, name, question, cards)
                            rows.append({"system": system, "user": user, "gold": gold})
                steps.append(rows)
    if len(steps) != STEPS or any(len(rows) != 8 for rows in steps):
        raise ValueError("Incomplete training data")
    held = {q for p in h.PANELS[1:] for q in h.prompts(p)}
    if held & {(r["system"], r["user"]) for rows in steps for r in rows}:
        raise ValueError("Overlapping probes")
    return steps


def guards(draw=SEED):
    rules, tools = s.n.lessons()
    logic = [v[0] for v in s.d.lessons()]
    later = [v for v in tools if "\nAction " in v["user"]]
    rng = random.Random(draw)
    decisions = rng.sample(rules, 32) + rng.sample(logic, 32) + rng.sample(later, 64)
    calculations = [
        items[2 * (i % 4)] for i, (items, _) in enumerate(s.lessons.lessons())
    ]
    if len(calculations) != 64 or len(decisions) != 128:
        raise ValueError("Guard size changed")
    return calculations, decisions


def config(k, data, training, retain):
    marker(k)
    kind = k.split("-")[1]
    sites = data["sites"]
    if k in REPEAT and sites["strong"] != width.FIXED["locked"]:
        raise ValueError("Discovery sites changed")
    layers = (
        width.FIXED["adjacent"]
        if kind == "near"
        else sites["strong" if kind == "open" else kind]
    )
    return {
        "version": 1,
        "key": k,
        "map": digest(data),
        "layers": layers,
        "parent": h.config()["source"],
        "protected": kind != "open",
        "training": digest(training),
        "guard": digest(retain),
        "lr": LR,
        "steps": STEPS,
        "seed": seed(k),
    }


def encode(tok, items):
    exercises, teacher = items
    rows = s.lessons.encode(tok, exercises)
    return (
        [x for x, _, _ in rows]
        + [x + work + s.END[:1] for x, work, _ in rows]
        + [s.n.transfer.encode(tok, r)[0] for r in teacher]
    )


def capture(engine, inputs, indices):
    import torch

    values = {i: [] for i in indices}
    hooks = []
    layers = s.n.base.core.layers_of(engine)

    def grab(i):
        def hook(mod, args):
            values[i].append(args[0][batch_rows, positions].detach().float())

        return hook

    try:
        for i in indices:
            hooks.append(layers[i].mlp.down_proj.register_forward_pre_hook(grab(i)))
        for start in range(0, len(inputs), 16):
            examples = [(x, [2]) for x in inputs[start : start + 16]]
            ids, (batch_rows, positions, _) = s.n.transfer.batch(
                examples, engine.tok.pad_token_id, "cuda"
            )
            s.n.base.core.backbone_of(engine)(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {i: torch.cat(v, 0) for i, v in values.items()}


def basis(x):
    import torch

    if x.ndim != 2 or x.shape[0] >= x.shape[1]:
        raise ValueError("Guards must leave a free subspace")
    # Thin SVD discards duplicate or numerically dependent rows.
    eigen, u = torch.linalg.eigh(x.double() @ x.double().T)
    keep = eigen > eigen.max() * 1e-10
    if not keep.any():
        raise ValueError("Empty activation span")
    return (x.double().T @ (u[:, keep] / eigen[keep].sqrt())).float().contiguous()


def project(delta, q):
    return delta - (delta @ q) @ q.T


def update(engine, parent, cfg, examples, anchors):
    import torch
    import torch.nn.functional as F

    indices = cfg["layers"]
    bases = {i: basis(anchors[i]) for i in indices}
    edits = list(parent)
    original = {i: parent[i][0].float() for i in indices}
    params = {i: torch.nn.Parameter(original[i].clone()) for i in indices}
    for i, v in params.items():
        edits[i] = (v, parent[i][1])
    opt = torch.optim.AdamW(
        params.values(), lr=LR, betas=(0.9, 0.98), weight_decay=0, fused=True
    )
    losses = []
    with torch.enable_grad(), s.d.install(engine, edits):
        for step, rows in enumerate(examples, 1):
            opt.param_groups[0]["lr"] = (
                LR * min(1, step / 3) * (0.55 + 0.45 * math.cos(math.pi * step / STEPS))
            )
            batch = s.n.transfer.batch(rows, engine.tok.pad_token_id, "cuda")
            weights = [
                w
                for _, y in rows
                for w in ([0.5] + [0.5 / (len(y) - 1)] * (len(y) - 1))
            ]
            opt.zero_grad(set_to_none=True)
            z, y = s.n.forward(engine, batch)
            ce = F.cross_entropy(z, y, reduction="none")
            loss = (ce * ce.new_tensor(weights)).sum() / len(rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if cfg["protected"]:
                with torch.no_grad():
                    for i, v in params.items():
                        v.copy_(original[i] + project(v - original[i], bases[i]))
            losses.append(float(loss.detach()))
            if step % 6 == 0:
                print("Step", step, mean(losses[-6:]), flush=True)
    result = [(a.detach().half(), b.detach().half()) for a, b in edits]
    return result, losses, {i: bases[i].shape[1] for i in indices}


def drift(params, initial, anchors):
    # Relative RMS drift of the learned update on the original fixed inputs.
    result = []
    for i, x in anchors.items():
        a, b = initial[i]
        new, _ = params[i]
        old = (x @ a.float().T) @ b.float().T
        change = (x @ (new.float() - a.float()).T) @ b.float().T
        result.append(float(change.norm() / old.norm().clamp_min(1e-8)))
    return result


def run(k):
    import torch

    data = h.checked()
    items = lessons(seed(k))
    retain = guards(seed(k))
    cfg = config(k, data, items, retain)
    path(k).parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed(k))
    with s.card_focus.deployed(s.n.SOURCE) as (engine, g), torch.no_grad():
        source = h.donor(g)
        batches = {p: h.c.batch(engine.tok, h.prompts(p)) for p in h.PANELS}

        def logits(p):
            return h.x.base.s.last(engine, batches[p])

        before = logits("original")
        with s.d.install(engine, source):
            parent = {p: logits(p) for p in batches}
            if any(
                h.measure(v) != data["panels"][p]["base"] for p, v in parent.items()
            ):
                raise ValueError("Parent mapping changed")
            anchors = capture(engine, encode(engine.tok, retain), cfg["layers"])
        print("Captured", len(anchors), flush=True)
        examples = [
            [s.n.transfer.encode(engine.tok, r) for r in rows] for rows in items
        ]
        result, losses, ranks = update(engine, source, cfg, examples, anchors)
        with s.d.install(engine, result):
            active = {p: logits(p) for p in batches}
        exported = s.d.export(g, path(k), result)
        with s.d.install(engine, exported):
            for p, v in active.items():
                if not torch.equal(v, logits(p)):
                    raise ValueError("Export drift")
        with s.d.install(engine, source):
            if not torch.equal(parent["original"], logits("original")):
                raise ValueError("Parent drift")
        if not torch.equal(before, logits("original")):
            raise ValueError("Rollback failed")
        record = {
            "loss": losses,
            "ranks": list(ranks.values()),
            "drift": drift(exported, source, anchors),
            "panels": {p: h.measure(v) for p, v in active.items()},
            "edits": {
                k: {"sha256": checksum(path(k)), "bytes": path(k).stat().st_size}
            },
        }
    validate(k, record)
    write(marker(k), {"config": cfg, "data": record, "digest": digest(record)})
    print("Verified", k, record["drift"], flush=True)


def validate(k, record):
    if (
        len(record["loss"]) != STEPS
        or len(record["drift"]) != h.COUNT
        or len(record["ranks"]) != h.COUNT
        or not all(0 < r <= 256 for r in record["ranks"])
        or any(not math.isfinite(v) or v < 0 for v in record["loss"] + record["drift"])
        or set(record["panels"]) != set(h.PANELS)
        or record["edits"]
        != {
            k: {
                "sha256": checksum(path(k)),
                "bytes": h.sites.path(h.PARENT).stat().st_size,
            }
        }
        or path(k).stat().st_size != h.sites.path(h.PARENT).stat().st_size
    ):
        raise ValueError("Invalid protected edit")


def checked(k):
    v = read(marker(k))
    if v["config"] != config(k, h.checked(), lessons(seed(k)), guards(seed(k))) or v[
        "digest"
    ] != digest(v["data"]):
        raise ValueError("Edited file or inputs changed")
    validate(k, v["data"])
    return v["data"]


def jobs(arms=FILES):
    from campaign import Work

    for k in arms:
        yield Work(
            "state-refit-" + k,
            marker(k),
            ("./torch-run", "state_protect.py", k),
            (h.DONE, width.marker("wide")) if k in REPEAT else (h.DONE,),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=FILES)
    run(p.parse_args().arm)
