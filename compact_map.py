"""Test which altered MLP outputs explain the loss of evidence handling after compression."""

import argparse
import math
import random
from contextlib import contextmanager
from statistics import mean

from compact_transfer import ROOT, inputs, model, verify
from core_fit import layers_of
from dispatch_probe import response
from evidence_policy import ACTIONS, action_ids, cases, protocol
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB
from subtraction_swap import exchange
from transfer import batch, encode
from width_study import SEEDS, read

COUNT = 4
DEPTH = 26


def batches(tok, split, device="cuda"):
    import torch

    data = []
    items = cases(split)
    ids = action_ids(tok)
    for j in range(0, len(items), 32):
        pairs = []
        labels = []
        for q in items[j : j + 32]:
            x, y = encode(tok, q.training())
            a = ACTIONS.index(q.gold[0])
            if y[0] != ids[a]:
                raise ValueError("Wrong first token")
            labels.append(a)
            pairs.append((x, y[:1]))
        b, (ix, pos, _) = batch(pairs, tok.pad_token_id, device)
        if len(ix) % 8 or not torch.equal(ix, torch.arange(len(b), device=device)):
            raise ValueError("Unaligned family")
        data.append(
            (
                (b, ix, pos, torch.tensor(ids, device=device)),
                torch.tensor(labels, device=device),
            )
        )
    return data


def values(engine, b):
    import torch

    tokens, labels = b
    logits = response(engine, tokens)
    return torch.log_softmax(logits, dim=1).gather(1, labels[:, None]).flatten()


def measure(engine, data):
    import torch

    # Per project and per state. Average over the two winner reversals.
    scores = torch.cat([values(engine, b) for b in data]).reshape(-1, 4, 2).mean(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite choice probabilities")
    return scores.cpu()


@contextmanager
def interpolate(layers, donors, gates, last):
    """Apply alternate MLP functions to the current hidden state, never a donor prompt."""
    import torch

    handles = []

    def hook(i, donor):
        def mix(module, args, y):
            with torch.no_grad():
                delta = donor(args[0]) - y
            final = torch.arange(y.shape[1], device=y.device)[None, :] == last[:, None]
            scale = torch.where(final, gates[i, :, 1, None], gates[i, :, 0, None])
            return y + delta * scale[..., None].to(y.dtype)

        return mix

    try:
        for i, (layer, other) in enumerate(zip(layers, donors, strict=True)):
            handles.append(layer.mlp.register_forward_hook(hook(i, other.mlp)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def derivative(engine, other, data):
    import torch

    rows = []
    for b in data:
        tokens, _, pos, _ = b[0]
        weights = torch.zeros(
            DEPTH, len(tokens), 2, device=tokens.device, requires_grad=True
        )
        with interpolate(layers_of(engine), layers_of(other), weights, pos):
            score = values(engine, b)
            (grad,) = torch.autograd.grad(score.sum(), weights)
        rows.append(grad.transpose(0, 1).detach().cpu())
    return torch.cat(rows).reshape(-1, 8, DEPTH, 2).mean(1)


def select(scores, widths):
    if (
        len(scores) != DEPTH
        or len(widths) != DEPTH
        or set(widths) != {8352, 5120}
        or widths.count(8352) != 6
        or not all(math.isfinite(v) for v in scores)
    ):
        raise ValueError("Changed block budget")
    rng = random.Random(343872)
    arms = {}
    for label, size, k in (("same", 5120, COUNT), ("wide", 8352, 1)):
        choices = [j for j, w in enumerate(widths) if w == size]
        ordered = sorted(choices, key=lambda j: -scores[j])
        arms[label] = ordered[:k]
        controls = sorted(ordered[k:], key=lambda j: abs(scores[j]))
        arms[label + "weak"] = controls[:k]
        arms[label + "random"] = rng.sample(controls[k:], k)
    return arms


def predictions(gradient):
    if len(gradient) != 12 or any(len(project) != DEPTH for project in gradient):
        raise ValueError("Invalid discovery panel")
    return [mean(a + b for a, b in block) for block in zip(*gradient, strict=True)]


def checked_map(seed):
    d = read(ROOT / str(seed) / "blocks.json")
    info = meta(seed)
    if info != d["meta"]:
        raise ValueError("Sources changed after discovery")
    expected = select(predictions(d["gradient"]), info["widths"])
    if seed != SEEDS[0]:
        first = checked_map(SEEDS[0])
        if info["widths"] != first["meta"]["widths"]:
            raise ValueError("Layer widths differ across seeds")
        expected = first["arms"]
    if (
        d["arms"] != expected
        or set(d["groups"]) != set(expected)
        or len(d["blocks"]) != DEPTH
    ):
        raise ValueError("Changed intervention sites")
    for panel in [
        d["baseline"],
        d["reference"],
        *d["blocks"],
        *(g[k] for g in d["groups"].values() for k in ("change", "reverse")),
    ]:
        if len(panel) != 24 or any(
            len(x) != 4 or not all(map(math.isfinite, x)) for x in panel
        ):
            raise ValueError("Incomplete replication")
    return d


def replay(engine, seed, group):
    """Verify that an independent file recreates the actual intervened computation."""
    import torch

    d = checked_map(seed)
    with torch.no_grad():
        scores = measure(engine, batches(engine.tok, "replicate"))
    delta = scores - torch.tensor(d["baseline"], dtype=scores.dtype)
    if not torch.equal(
        delta, torch.tensor(d["groups"][group]["change"], dtype=scores.dtype)
    ):
        raise RuntimeError("Export did not reproduce MLP intervention")
    print("Restored group", group, "verified on", len(scores), "families", flush=True)


def meta(seed):
    compact = model(seed, "joint")
    donor, _ = inputs(seed, "joint")
    return {
        "model": verify(compact),
        "donor": read(LAB / donor / "export.json")["digest"],
        "widths": read(LAB / donor / "width.json")["ffn_widths"],
        "seed": seed,
        "map": protocol("map"),
        "replicate": protocol("replicate"),
        "count": COUNT,
    }


def run(seed):
    import torch

    info = meta(seed)
    left, fp = load_checked(model(seed, "joint"))
    right, ref = load_checked(inputs(seed, "joint")[0])
    if fp != info["model"] or ref != info["donor"]:
        raise ValueError("Different donor or recipient")
    left.model.requires_grad_(False)
    right.model.requires_grad_(False)
    a, b = layers_of(left), layers_of(right)
    data = batches(left.tok, "map")
    grad = derivative(left, right, data)
    arms = select(predictions(grad.tolist()), info["widths"])
    if seed != SEEDS[0]:
        first = checked_map(SEEDS[0])
        if first["meta"] != meta(SEEDS[0]) or first["meta"]["widths"] != info["widths"]:
            raise ValueError("Invalid seed replay")
        arms = first["arms"]
    print("Locked sites", arms, flush=True)
    data = batches(left.tok, "replicate")
    with torch.no_grad():
        baseline = measure(left, data)
        reference = measure(right, data)
        with exchange(a, b, list(range(DEPTH))):
            if not torch.equal(measure(left, data), reference):
                raise RuntimeError("Whole exchange did not recover donor")
        single = []
        grouped = {}
        for i in range(DEPTH):
            with exchange(a, b, [i]):
                diff = measure(left, data) - baseline
            single.append(diff.tolist())
            print("Block", i, round(float(diff.mean()), 4), flush=True)
        for arm, sites in arms.items():
            with exchange(a, b, sites):
                diff = measure(left, data) - baseline
                reverse = measure(right, data) - reference
            if not torch.equal(measure(left, data), baseline) or not torch.equal(
                measure(right, data), reference
            ):
                raise RuntimeError("Behavior not restored")
            grouped[arm] = {"change": diff.tolist(), "reverse": reverse.tolist()}
            print(arm, float(diff.mean()), float(reverse.mean()), flush=True)
    if fingerprint(left.model) != fp or fingerprint(right.model) != ref:
        raise RuntimeError("Source changed")
    write(
        ROOT / str(seed) / "blocks.json",
        {
            "meta": info,
            "arms": arms,
            "gradient": grad.tolist(),
            "baseline": baseline.tolist(),
            "reference": reference.tolist(),
            "blocks": single,
            "groups": grouped,
        },
    )


def job(seed):
    from campaign import Work
    from evidence_policy import ROOT as policies

    deps = [policies / model(seed, "joint") / "complete.json"]
    if seed != SEEDS[0]:
        deps.append(ROOT / str(SEEDS[0]) / "blocks.json")
    return Work(
        f"compact-blocks-{seed}",
        ROOT / str(seed) / "blocks.json",
        ("./torch-run", "compact_map.py", str(seed)),
        tuple(deps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
