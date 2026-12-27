"""Limit each learned output update to the columns of four selected attention heads."""

import argparse
import math
from types import SimpleNamespace

from binding import source
from binding_probe import SPAN
from core_fit import layers_of
from dispatch_probe import GAIN, LAYERS, PER_LAYER, by_layer, identity, measure, prepare
from dispatch_study import ACTIONS, ARMS, ROOT, examples, first_ids, protocol, trained
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from policy_train import TEMPERATURE, WEIGHT, loss_function, targets
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import fit
from width_study import SEEDS, read

SETTINGS = {"rank": 8, "lr": 0.0006, "batch": 16}


def guidance(arm):
    if arm in ("explicit", "repeat"):
        from dispatch_cues import checked

        return checked("both" if arm == "explicit" else "repeat")
    data = read(ROOT / "teacher/supervision.json")
    if data["model"] != path_for("teacher").name or data["protocol"] != protocol("fit"):
        raise ValueError("Different supervision")
    return data


def recipe(seed, arm):
    scan = read(ROOT / str(seed) / "scan.json")
    if scan["meta"] != identity(seed) or arm not in ARMS:
        raise ValueError("Changed head selection")
    group = arm.removeprefix("key")
    key = group if group in ("random", "weak") else "selected"
    sites = scan["sites"][key]
    by_layer(sites)
    meta = {
        "source": scan["meta"]["student"],
        "seed": seed,
        "sites": sites,
        "scan": digest(scan),
        "arm": arm,
    }
    if arm == "gain":
        return {**meta, "gain": GAIN}
    guide = guidance(arm)
    return {
        **meta,
        "settings": SETTINGS,
        "teacher": digest(guide),
        "temperature": TEMPERATURE,
        "weight": WEIGHT,
    }


def columns(heads, span, device):
    import torch

    if len(set(heads)) != len(heads) or not heads or min(heads) < 0 or span <= 0:
        raise ValueError("Bad head indices")
    return (
        torch.tensor(heads, device=device)[:, None] * span
        + torch.arange(span, device=device)
    ).flatten()


def adapter(module, heads, rank, span=SPAN):
    import torch
    import torch.nn.functional as F
    from torch import nn

    w = module.weight
    idx = columns(heads, span, w.device)
    if idx.max() >= w.shape[1]:
        raise ValueError("Bad head width")
    a = nn.Parameter(torch.empty(rank, len(idx), device=w.device))
    b = nn.Parameter(torch.zeros(w.shape[0], rank, device=w.device))
    nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def update(_, inputs, output):
        x = inputs[0].index_select(-1, idx)
        return output + 2.0 * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    handle = module.register_forward_hook(update)

    @torch.no_grad()
    def merge():
        handle.remove()
        new = (w.index_select(1, idx).float() + 2.0 * (b @ a)).to(w.dtype)
        if not torch.isfinite(new).all():
            raise ValueError("Invalid merged edit")
        module.weight = nn.Parameter(w.index_copy(1, idx, new), requires_grad=False)

    return (a, b), merge, handle


def learn(engine, spec, modules, handles):
    import torch
    from torch import nn

    seed = spec["seed"]
    arm = spec["arm"]
    if arm == "gain":
        for i, m in modules.items():
            factors = torch.ones(m.weight.shape[1] // SPAN, device=m.weight.device)
            for layer, head, sign in spec["sites"]:
                if layer == i:
                    factors[head] += sign * GAIN
            m.weight = nn.Parameter(
                (m.weight.float() * factors.repeat_interleave(SPAN)).to(m.weight.dtype),
                requires_grad=False,
            )
        return 0
    items = examples("fit")
    supervision = guidance(arm)
    mode = (
        "keys" if arm.startswith("key") else "shuffled" if arm == "shuffled" else "soft"
    )
    labels, goals = targets(
        items, supervision, mode, "cuda", initials=tuple(x[0] for x in ACTIONS)
    )
    token_loss = loss_function(first_ids(engine.tok), labels, goals)
    groups = by_layer(spec["sites"])
    torch.manual_seed(seed)
    adapters = []
    total = 0
    for i, layer in sorted(modules.items()):
        pair, merge, handle = adapter(layer, groups[i], SETTINGS["rank"])
        handles.append(handle)
        total += sum(p.numel() for p in pair)
        adapters.append((pair, merge))
    if total != LAYERS * SETTINGS["rank"] * (
        PER_LAYER * SPAN + engine.model.config.hidden_size
    ):
        raise RuntimeError("Unmatched adapter capacity")
    merged = fit(
        engine,
        [q.training() for q in items],
        SimpleNamespace(seed=seed, **SETTINGS),
        adapter_layers=(),
        extra_adapters=adapters,
        action_loss=token_loss,
    )
    if len(merged) != LAYERS or fingerprint(engine.model) != spec["source"]:
        raise RuntimeError("Unexpected parameter change")
    for merge in merged:
        merge()
    return total


def run(seed, arm):
    import torch

    spec = recipe(seed, arm)
    engine, fp = load_checked(source(seed))
    engine.model.requires_grad_(False)
    if fp != spec["source"]:
        raise RuntimeError("Wrong student")
    modules = {
        i: layers_of(engine)[i].self_attn.o_proj for i in by_layer(spec["sites"])
    }
    originals = {i: m.weight for i, m in modules.items()}
    name = trained(seed, arm)
    target = LAB / name
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    handles = []
    try:
        trained_count = learn(engine, spec, modules, handles)
        with torch.no_grad():
            validation = measure(engine, prepare(engine.tok, "replicate"))
            store(engine, tmp)
        check = read(tmp / "export.json")
        before = read(LAB / source(seed) / "export.json")
        if (
            any(check[k] != before[k] for k in ("bytes", "parameters"))
            or check["digest"] == fp
        ):
            raise ValueError("Unmatched size or unchanged parameters")
        write(
            tmp / "contrast.json",
            {
                "digest": check["digest"],
                "scores": validation.tolist(),
                "trained": trained_count,
            },
        )
    finally:
        for h in handles:
            h.remove()
        for i, w in originals.items():
            modules[i].weight = w
        if fingerprint(engine.model) != fp:
            raise RuntimeError("Failed source restoration")
    write(tmp / "dispatch.json", spec)
    tmp.rename(target)


def verify(name, engine, fp):
    import torch

    _, seed, arm = name.split("_")
    if read(LAB / name / "dispatch.json") != recipe(int(seed), arm):
        raise RuntimeError("Wrong export")
    with torch.no_grad():
        scores = measure(engine, prepare(engine.tok, "replicate"))
    record = read(LAB / name / "contrast.json")
    if fp != record["digest"] or record["scores"] != scores.tolist():
        raise RuntimeError("Different contrast after reload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=ARMS)
    a = parser.parse_args()
    run(a.seed, a.arm)
