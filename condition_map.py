"""Find attention heads that distinguish matching evidence from two crossed controls."""

import argparse

from binding_probe import DEPTH, HEADS, gated
from condition_study import ROOT, SIZE, panel, protocol, source
from core_fit import layers_of
from dispatch_probe import GAIN, LAYERS, PER_LAYER, changes, response, select
from evidence_policy import ACTIONS, action_ids
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB
from transfer import batch, encode
from width_study import SEEDS, read


def prepare(tok, split, device="cuda"):
    import torch

    examples = panel(split)
    ids = action_ids(tok)
    data = []
    for start in range(0, len(examples), SIZE):
        items = []
        for i, q in enumerate(examples[start : start + SIZE]):
            x, y = encode(tok, q.training())
            if ids[ACTIONS.index(q.gold[0])] != y[0]:
                raise ValueError("Incorrect action prefix")
            for flag in (1, 2, 4, 8):
                if (
                    i & flag
                    and sum(a != b for a, b in zip(x, items[i ^ flag][0], strict=True))
                    != 1
                ):
                    raise ValueError("Unaligned prompt intervention")
            items.append((x, y[:1]))
        tokens, (idx, pos, _) = batch(items, tok.pad_token_id, device)
        data.append((tokens, idx, pos, torch.tensor(ids, device=device)))
    return data


def contrast(logits):
    import torch

    if logits.ndim != 2 or logits.shape[-1] != 4 or len(logits) % SIZE:
        raise ValueError("Incomplete grid")
    # For each call budget and winner reversal, subtract off-diagonal
    # answer-vs-defer evidence from the diagonal. Single-word effects cancel.
    gap = torch.logsumexp(logits[:, :2], dim=1) - torch.logsumexp(logits[:, 2:], dim=1)
    z = gap.reshape(-1, 2, 2, 4).mean(2)
    return ((z[:, :, 0] + z[:, :, 3]) - (z[:, :, 1] + z[:, :, 2])) / 2


def gradient(engine, data):
    import torch

    rows = []
    for b in data:
        scale = torch.ones(DEPTH, 1, HEADS, device=b[0].device, requires_grad=True)
        with gated(layers_of(engine), scale):
            score = contrast(response(engine, b)).mean()
            (grad,) = torch.autograd.grad(score, scale)
        rows.append(grad[:, 0].detach())
    return torch.stack(rows)


def measure(engine, data):
    import torch

    scores = torch.cat([response(engine, b) for b in data])
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid action logits")
    return contrast(scores).cpu()


def meta(seed):
    return {
        "model": read(LAB / source(seed) / "export.json")["digest"],
        "seed": seed,
        "map": protocol("map"),
        "replicate": protocol("replicate"),
        "gain": GAIN,
        "layers": LAYERS,
        "heads": PER_LAYER,
    }


def scan(seed):
    import torch

    info = meta(seed)
    engine, fp = load_checked(source(seed))
    if fp != info["model"]:
        raise ValueError("Source mismatch")
    engine.model.requires_grad_(False)
    rows = gradient(engine, prepare(engine.tok, "map"))
    if seed == SEEDS[0]:
        sites = select(rows.cpu())
    else:
        reference = read(ROOT / str(SEEDS[0]) / "scan.json")
        if reference["meta"] != meta(SEEDS[0]):
            raise ValueError("Changed locked sites")
        sites = reference["sites"]
    replay = prepare(engine.tok, "replicate")
    arms = {}
    with torch.no_grad():
        base = measure(engine, replay)
        for arm, group in sites.items():
            factor = changes(group, rows.device)
            with gated(layers_of(engine), factor):
                delta = measure(engine, replay) - base
            if not torch.equal(base, measure(engine, replay)):
                raise RuntimeError("Activation rollback failed")
            prediction = float((rows.mean(0) * (factor[:, 0] - 1)).sum())
            arms[arm] = {"prediction": prediction, "change": delta.tolist()}
            print(arm, prediction, delta.mean(0).tolist(), flush=True)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Source changed during activation map")
    write(
        ROOT / str(seed) / "scan.json",
        {"meta": info, "sites": sites, "base": base.tolist(), "arms": arms},
    )


def jobs(seed):
    from campaign import Work

    name = source(seed)
    deps = (LAB / name / "export.json",)
    if seed != SEEDS[0]:
        deps += (ROOT / str(SEEDS[0]) / "scan.json",)
    yield Work(
        f"condition-map-{seed}",
        ROOT / str(seed) / "scan.json",
        ("./torch-run", "condition_map.py", str(seed)),
        deps,
    )
    yield Work(
        "condition-" + name,
        ROOT / name / "complete.json",
        ("./torch-run", "condition_study.py", name),
        (LAB / name / "export.json",),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    scan(p.parse_args().seed)
