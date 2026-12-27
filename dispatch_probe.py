"""Locate attention heads whose effect on the next action depends on missing evidence."""

import argparse
import random

from binding import source
from binding_probe import DEPTH, HEADS, gated
from core_fit import backbone_of, layers_of
from dispatch_study import ROOT, examples, first_ids, protocol
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB
from transfer import batch, encode
from width_study import SEEDS, read

LAYERS, PER_LAYER, GAIN = 8, 4, 0.20


def prepare(tok, tag, device="cuda"):
    import torch

    ids = first_ids(tok)
    qs = examples(tag)
    batches = []
    for j in range(0, len(qs), 16):
        items = []
        for q in qs[j : j + 16]:
            x, y = encode(tok, q.training())
            if (
                y[:1]
                != tok.encode(" " + q.gold.split()[0], add_special_tokens=False)[:1]
                or y[0] not in ids
            ):
                raise ValueError("Action boundary changed")
            items.append((x, y[:1]))
        data, (idx, loc, _) = batch(items, tok.pad_token_id, device)
        batches.append((data, idx, loc, torch.tensor(ids, device=device)))
    return batches


def response(engine, b):
    tokens, idx, loc, digits = b
    h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    return engine.model.lm_head(h[idx, loc]).index_select(1, digits).float()


def contrasts(logits):
    import torch

    if logits.ndim != 2 or logits.shape[-1] != 4 or len(logits) % 8:
        raise ValueError("Expected complete evidence families")
    z = logits.reshape(-1, 2, 4, 4)
    # Hold question polarity fixed. Each tool should become more likely relative
    # to answering when it is needed than in either of the other two states.
    gap = z[..., :2] - torch.logsumexp(z[..., 2:], dim=-1, keepdim=True)
    no, card, complete = gap[:, :, 0], gap[:, :, 1], gap[:, :, 2:].mean(2)
    return torch.stack(
        [
            no[..., 0] - (card[..., 0] + complete[..., 0]) / 2,
            card[..., 1] - (no[..., 1] + complete[..., 1]) / 2,
        ],
        -1,
    ).mean(1)


def gradient(engine, data):
    import torch

    results = []
    for b in data:
        gain = torch.ones(
            DEPTH, len(b[0]) // 8, HEADS, device=b[0].device, requires_grad=True
        )
        with gated(layers_of(engine), gain.repeat_interleave(8, dim=1)):
            score = contrasts(response(engine, b)).mean(1)
            (grad,) = torch.autograd.grad(score.sum(), gain)
        results.append(grad.detach().transpose(0, 1))
    return torch.cat(results)


def select(rows):
    import torch

    if rows.shape[1:] != (DEPTH, HEADS) or not torch.isfinite(rows).all():
        raise ValueError("Bad sensitivity map")
    estimate = rows.mean(0)
    values, indices = estimate.abs().topk(PER_LAYER, dim=1)
    layers = values.sum(1).topk(LAYERS).indices.tolist()
    selected, randomized, low = [], [], []
    rng = random.Random(18315)
    for i in sorted(layers):
        winners = indices[i].tolist()
        left = sorted(set(range(HEADS)) - set(winners))
        other = rng.sample(left, PER_LAYER)
        bottom = sorted(left, key=lambda j: abs(float(estimate[i, j])))[:PER_LAYER]
        for head, b, c in zip(winners, other, bottom, strict=True):
            sign = 1 if estimate[i, head] > 0 else -1
            selected.append([i, head, sign])
            randomized.append([i, b, sign])
            low.append([i, c, sign])
    return {
        "selected": selected,
        "random": randomized,
        "weak": low,
        "reverse": [[i, j, -d] for i, j, d in selected],
    }


def by_layer(sites):
    result = {}
    for i, j, d in sites:
        if i not in range(DEPTH) or j not in range(HEADS) or d not in (-1, 1):
            raise ValueError("Invalid site")
        result.setdefault(i, []).append(j)
    if (
        len(sites) != LAYERS * PER_LAYER
        or len(result) != LAYERS
        or any(len(set(v)) != PER_LAYER for v in result.values())
    ):
        raise ValueError("Site count changed")
    return result


def changes(sites, device):
    import torch

    by_layer(sites)
    value = torch.ones(DEPTH, 1, HEADS, device=device)
    for i, j, d in sites:
        value[i, 0, j] += d * GAIN
    return value


def identity(seed):
    return {
        "student": read(LAB / source(seed) / "export.json")["digest"],
        "seed": seed,
        "fit": protocol("fit"),
        "replicate": protocol("replicate"),
        "layers": LAYERS,
        "heads": PER_LAYER,
        "gain": GAIN,
    }


def measure(engine, data):
    import torch

    return contrasts(torch.cat([response(engine, b) for b in data])).cpu()


def run(seed):
    import torch

    engine, identity_before = load_checked(source(seed))
    meta = identity(seed)
    if identity_before != meta["student"]:
        raise ValueError("Changed student")
    engine.model.requires_grad_(False)
    rows = gradient(engine, prepare(engine.tok, "fit"))
    selections = (
        select(rows.cpu())
        if seed == SEEDS[0]
        else read(ROOT / str(SEEDS[0]) / "scan.json")["sites"]
    )
    replay = prepare(engine.tok, "replicate")
    results = {}
    with torch.no_grad():
        before = measure(engine, replay)
        for arm, sites in selections.items():
            scales = changes(sites, rows.device)
            with gated(layers_of(engine), scales):
                actual = measure(engine, replay)
            if not torch.equal(before, measure(engine, replay)):
                raise RuntimeError("Failed activation restoration")
            diff = actual - before
            results[arm] = {
                "predicted": float((rows.mean(0) * (scales[:, 0] - 1)).sum()),
                "change": diff.tolist(),
            }
            print(arm, results[arm]["predicted"], diff.mean(0).tolist(), flush=True)
    if fingerprint(engine.model) != identity_before:
        raise RuntimeError("Changed parameters")
    write(
        ROOT / str(seed) / "scan.json",
        {
            "meta": meta,
            "sites": selections,
            "baseline": before.tolist(),
            "arms": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
