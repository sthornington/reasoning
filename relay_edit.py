"""Exchange a causal prefix state and fit a small edit with counterfactual targets."""

import argparse
from contextlib import contextmanager

from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from relay_study import ARMS, DIRECT, ROOT, edited, panel, protocol, source
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import encode
from width_study import SEEDS, read

SITES = (4, 7, 10, 13, 16, 19, 22)
SPAN = 4
BATCH = 16
SETTINGS = {"epochs": 3, "rank": 8, "rate": 0.00035, "radius": 3}


def scanfile(seed):
    return ROOT / str(seed) / "scan.json"


def meta(seed):
    return {
        "source": read(LAB / source(seed) / "export.json")["digest"],
        "discovery": protocol("map"),
        "replication": protocol("replicate"),
        "sites": list(SITES),
        "span": SPAN,
        "batch": BATCH,
        "seed": seed,
    }


def tensors(tok, split, device="cuda"):
    import torch

    data, ends = [], set()
    marker = tok.encode(" Find the box.\n", add_special_tokens=False)
    if len(marker) != SPAN:
        raise ValueError("Unexpected junction width")
    for q in panel(split):
        x, y = encode(tok, {"system": DIRECT, "user": q.prompt, "gold": q.gold})
        if len(y) != 2 or y[1] != tok.eos_token_id:
            raise ValueError("Expected a single letter")
        hits = [i for i in range(len(x)) if x[i : i + SPAN] == marker]
        if len(hits) != 1:
            raise ValueError("Missing junction")
        ends.add(hits[0])
        data.append((x, y[0]))
    if len(ends) != 1 or len(data) % BATCH:
        raise ValueError("Unmatched junctions")
    pos = ends.pop()
    for j in range(0, len(data), 8):
        block = data[j : j + 8]
        for i, (x, y) in enumerate(block):
            if (
                x[: pos + SPAN] != block[i ^ 1][0][: pos + SPAN]
                or x[pos:] != block[i ^ 6][0][pos:]
                or y != block[i ^ 4][1]
                or y in (block[i ^ 7][1], block[i ^ 6][1])
                or x[:4] != block[i ^ 7][0][:4]
            ):
                raise ValueError("Bad crossed relay inputs")
    x, y = zip(*data, strict=True)
    return torch.tensor(x, device=device), torch.tensor(y, device=device), pos


@contextmanager
def exchange(layer, start, donors):
    """Copy only the junction. Updates backpropagate through donor and recipient."""

    def patch(module, args):
        h = args[0]
        if h.shape[0] != len(donors) or h.shape[1] < start + SPAN or start < 0:
            raise ValueError("Invalid intervention batch")
        out = h.clone()
        out[:, start : start + SPAN] = h[donors, start : start + SPAN]
        return (out, *args[1:])

    handle = layer.register_forward_pre_hook(patch)
    try:
        yield
    finally:
        handle.remove()


def logits(engine, x):
    h = backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state
    return engine.model.lm_head(h[:, -1]).float()


def margin(z, y):
    import torch

    idx = torch.arange(len(y), device=y.device)
    return z[idx, y] - z[idx, y[idx ^ 2]]


def probe(engine, data, layer, kind):
    import torch

    x, y, pos = data
    result = []
    with torch.no_grad():
        for a, b in zip(x.split(BATCH), y.split(BATCH), strict=True):
            if kind == "clean":
                z = logits(engine, a)
            else:
                mask = {"same": 5, "change": 7, "early": 7}[kind]
                donors = torch.arange(len(b), device=a.device) ^ mask
                with exchange(
                    layers_of(engine)[layer], 0 if kind == "early" else pos, donors
                ):
                    z = logits(engine, a)
            result.append(margin(z, b))
    values = torch.cat(result).reshape(-1, 8)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite relay score")
    return values.cpu()


def contrasts(engine, data, site):
    same, change = [probe(engine, data, site, k) for k in ("same", "change")]
    return (same - change).mean(1).tolist()


def diagnostics(engine, data, sites):
    clean = probe(engine, data, None, "clean")
    output = {"clean": clean.tolist()}
    for label, site in sites.items():
        same, change = [probe(engine, data, site, k) for k in ("same", "change")]
        output[label] = (same - change).mean(1).tolist()
        output[label + "_same"] = same.tolist()
        output[label + "_change"] = change.tolist()
    if not probe(engine, data, sites["selected"], "early").equal(clean) or not probe(
        engine, data, None, "clean"
    ).equal(clean):
        raise RuntimeError("Causal prefix or hook removal failed")
    return output


def choose(scan):
    from statistics import mean

    effects = {int(k): mean(v) for k, v in scan.items()}
    if set(effects) != set(SITES):
        raise ValueError("Incomplete candidate scan")
    best = max(SITES, key=effects.get)
    return {
        "selected": best,
        "weak": min((i for i in SITES if i != best), key=lambda i: abs(effects[i])),
    }


def checked(seed):
    state = read(scanfile(seed))
    expected = (
        choose(state["discovery"]) if seed == SEEDS[0] else checked(SEEDS[0])["sites"]
    )
    if state["meta"] != meta(seed) or state["sites"] != expected:
        raise ValueError("Wrong relay sites or source")
    return state


def scan(seed):
    engine, fp = load_checked(source(seed))
    info = meta(seed)
    if info["source"] != fp:
        raise ValueError("Changed student")
    data = tensors(engine.tok, "map")
    discovery = {}
    for layer in SITES:
        discovery[str(layer)] = contrasts(engine, data, layer)
        print(
            "Relay",
            layer,
            sum(discovery[str(layer)]) / len(discovery[str(layer)]),
            flush=True,
        )
    sites = choose(discovery) if seed == SEEDS[0] else checked(SEEDS[0])["sites"]
    replication = diagnostics(engine, tensors(engine.tok, "replicate"), sites)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Relay scan changed weights")
    write(
        scanfile(seed),
        {
            "meta": info,
            "discovery": discovery,
            "sites": sites,
            "replication": replication,
        },
    )


def matched(direct, long):
    from string import ascii_uppercase

    labels = {"direct": [], "deliberating": []}
    for q, a, b in zip(panel("fit"), direct, long, strict=True):
        if any(r["uid"] != q.uid for r in (a, b)):
            raise ValueError("Mismatched relay teacher")
        use = all(
            r["done"] and len(r["answer"]) == 1 and r["answer"] in ascii_uppercase
            for r in (a, b)
        )
        for mode, r in (("direct", a), ("deliberating", b)):
            labels[mode].append(r["answer"] if use else None)
    if sum(v is not None for v in labels["direct"]) < len(direct) // 2:
        raise ValueError("Too few matched relay answers")
    return labels


def labels(arm):
    from infer import path_for
    from relay_study import check, path

    if arm in ("key", "keyplain"):
        return [q.gold for q in panel("fit")]
    targets = matched(
        *(
            check(read(path("teacher", "fit", m)), path_for("teacher").name, "fit", m)
            for m in ("direct", "deliberating")
        )
    )
    return targets["direct" if arm == "quick" else "deliberating"]


def spec(seed, arm):
    state = checked(seed)
    targets = labels(arm)
    site = state["sites"]["selected"]
    return {
        "scan": digest(state),
        "seed": seed,
        "arm": arm,
        "settings": SETTINGS,
        "source": state["meta"]["source"],
        "training": protocol("fit"),
        "labels": digest(targets),
        "used": sum(v is not None for v in targets),
        "site": state["sites"]["weak"] if arm == "weak" else site,
        "layers": list(range(site - SETTINGS["radius"], site + SETTINGS["radius"])),
    }


def permutation(arm, bit):
    """Eight ordinary rows and eight exchanged rows. Every label occurs once."""
    if arm not in ARMS or bit not in (0, 1):
        raise ValueError("Invalid relay permutation")
    donors, targets = [], []
    for i in range(BATCH):
        mask = 0
        if i >= 8 and arm not in ("plain", "keyplain"):
            change = (i & 1) == bit and arm != "sham"
            mask = 7 if change else 5
        donors.append(i ^ mask)
        targets.append(i ^ (mask & 6))
    return donors, targets


def fit(engine, info, modules, handles):
    import math
    import random
    from contextlib import nullcontext

    import torch
    import torch.nn.functional as F

    from transfer import low_rank

    arm = info["arm"]
    x, gold, start = tensors(engine.tok, "fit")
    targets = labels(arm)
    if digest(targets) != info["labels"]:
        raise ValueError("Changed relay labels")
    answers = []
    for label in targets:
        if label is None:
            answers.append(-100)
            continue
        (token,) = engine.tok.encode(" " + label, add_special_tokens=False)
        answers.append(token)
    y = torch.tensor(answers, device=x.device)
    if arm in ("key", "keyplain") and not torch.equal(y, gold):
        raise ValueError("Wrong relay keys")
    torch.manual_seed(info["seed"])
    rng = random.Random(info["seed"])
    params, merges = [], []
    for m in modules:
        pair, merge = low_rank(m, SETTINGS["rank"], handles=handles)
        params.extend(pair)
        merges.append(merge)
    optimizer = torch.optim.AdamW(
        params, lr=SETTINGS["rate"], betas=(0.9, 0.98), weight_decay=0.0, fused=True
    )
    families = list(range(len(x) // 8))
    steps = SETTINGS["epochs"] * len(x) // BATCH
    step = 0
    for _ in range(SETTINGS["epochs"]):
        rng.shuffle(families)
        for j in range(0, len(families), 2):
            step += 1
            ids = [8 * f + k for f in families[j : j + 2] for k in range(8)]
            donors, tgt = permutation(arm, rng.randrange(2))
            target = y[ids][tgt]
            used = target != -100
            if not used.any():
                raise ValueError("Empty relay minibatch")
            eos = engine.tok.eos_token_id
            tokens = torch.cat([x[ids], torch.where(used, target, eos)[:, None]], dim=1)
            answers = torch.stack([target, torch.where(used, eos, -100)], dim=1)
            patch = (
                nullcontext()
                if arm in ("plain", "keyplain")
                else exchange(layers_of(engine)[info["site"]], start, donors)
            )
            optimizer.param_groups[0]["lr"] = (
                SETTINGS["rate"]
                * min(1, step / 4)
                * (0.55 + 0.45 * math.cos(math.pi * step / steps))
            )
            optimizer.zero_grad(set_to_none=True)
            with patch:
                hidden = backbone_of(engine)(
                    input_ids=tokens, use_cache=False
                ).last_hidden_state
                z = engine.model.lm_head(hidden[:, -2:]).float()
                loss = F.cross_entropy(z.flatten(0, 1), answers.flatten())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 12 == 0:
                print("Relay", arm, step, steps, loss.item(), norm.item(), flush=True)
    for merge in merges:
        merge()
    return sum(p.numel() for p in params)


def train(seed, arm):
    from distill_answers import store

    info = spec(seed, arm)
    state = checked(seed)
    engine, fp = load_checked(source(seed))
    if fp != info["source"]:
        raise ValueError("Changed relay source")
    engine.model.requires_grad_(False)
    panels = tensors(engine.tok, "replicate")
    before = state["replication"]
    if diagnostics(engine, panels, state["sites"]) != before:
        raise RuntimeError("Relay source mismatch")
    blocks = layers_of(engine)
    modules = [
        getattr(blocks[i].self_attn, k)
        for i in info["layers"]
        for k in ("q_proj", "v_proj")
    ]
    frozen = [m.weight for m in modules]
    handles = []
    name = edited(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    try:
        count = fit(engine, info, modules, handles)
        after = diagnostics(engine, panels, state["sites"])
        store(engine, tmp)
        original = read(LAB / source(seed) / "export.json")
        export = read(tmp / "export.json")
        if (
            export["digest"] == fp
            or count <= 0
            or any(original[k] != export[k] for k in ("bytes", "parameters"))
        ):
            raise ValueError("Invalid relay edit size or fingerprint")
        write(tmp / "width.json", read(LAB / source(seed) / "width.json"))
    finally:
        for h in handles:
            h.remove()
        for m, w in zip(modules, frozen, strict=True):
            m.weight = w
        if (
            fingerprint(engine.model) != fp
            or diagnostics(engine, panels, state["sites"]) != before
        ):
            raise RuntimeError("Relay rollback failed")
    write(
        tmp / "relay.json",
        {
            "model": export["digest"],
            "spec": info,
            "trainable": count,
            "replication": after,
        },
    )
    tmp.rename(LAB / name)


def replay(engine, seed, arm, fp):
    state = checked(seed)
    if arm == "base":
        expected = state["replication"]
        ref = state["meta"]["source"]
    else:
        record = read(LAB / edited(seed, arm) / "relay.json")
        if record["spec"] != spec(seed, arm):
            raise ValueError("Changed training data")
        expected = record["replication"]
        ref = record["model"]
    if ref != fp or expected != diagnostics(
        engine, tensors(engine.tok, "replicate"), state["sites"]
    ):
        raise RuntimeError("Relay measurements changed after reload")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=["map", *ARMS])
    a = p.parse_args()
    if a.arm == "map":
        scan(a.seed)
    else:
        train(a.seed, a.arm)
