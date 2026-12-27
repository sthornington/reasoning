"""Locate selective attention heads, then measure actual group interventions."""

import argparse
import random
from contextlib import contextmanager

from binding import CELLS, ROOT, protocol, questions
from core_fit import backbone_of, layers_of
from host_snapshot import fingerprint
from inquiry import write
from operands import digit_ids, source, training
from route_transfer import load_checked
from skills_probe import LAB
from transfer import batch, encode
from width_study import SEEDS, read

DEPTH, HEADS, KV, SPAN = 26, 32, 8, 128
FAN = HEADS // KV
SELECT = 24
STEP = 0.25


def prepare(tok, tag, device="cuda"):
    import torch

    digits = digit_ids(tok)
    data = questions(tag)
    batches = []
    for j in range(0, len(data), len(CELLS)):
        pairs = []
        for i, q in enumerate(data[j : j + len(CELLS)]):
            x, y = encode(tok, training(q))
            if len(y) != 4 or y[1:3] != [digits[int(d)] for d in q.answer]:
                raise ValueError("Unexpected answer encoding")
            for flag in (2, 4):
                if i & flag:
                    count = sum(
                        a != b for a, b in zip(x, pairs[i ^ flag][0], strict=True)
                    )
                    if count != 1:
                        raise ValueError("Unaligned names")
            pairs.append((x, y[:3]))
        tokens, (idx, pos, labels) = batch(pairs, tok.pad_token_id, device)
        mask = torch.arange(len(idx), device=device) % 3 != 0
        batches.append((tokens, idx[mask], pos[mask], labels[mask]))
    return batches


@contextmanager
def gated(layers, gates):
    handles = []

    def hook(i):
        def apply(module, args):
            x = args[0]
            gain = gates[i]
            if (
                x.shape[-1] != HEADS * SPAN
                or gain.shape[-1] != HEADS
                or len(gain) not in (1, len(x))
            ):
                raise ValueError("Invalid head shape")
            outputs = x.unflatten(-1, (HEADS, SPAN)) * gain[:, None, :, None].to(
                x.dtype
            )
            return (outputs.flatten(-2),)

        return apply

    try:
        if len(layers) != len(gates):
            raise ValueError("Unaligned layer count")
        for i, layer in enumerate(layers):
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def forward(engine, b):
    import torch.nn.functional as F

    tokens, idx, pos, labels = b
    h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    logits = engine.model.lm_head(h[idx, pos])
    return (
        -F.cross_entropy(logits.float(), labels, reduction="none")
        .view(len(tokens), 2)
        .sum(1)
    )


def reduce_cells(scores):
    import torch

    # Family, 16 cells, optional head dimensions. Average by operation and requested position.
    if scores.size(1) != 16 or not torch.isfinite(scores).all():
        raise ValueError("Invalid scores")
    return torch.stack(
        [
            scores[
                :,
                [
                    j
                    for j, (order, target, _, op) in enumerate(CELLS)
                    if op == calc and order ^ target == position
                ],
            ].mean(1)
            for calc in (0, 1)
            for position in (0, 1)
        ],
        dim=1,
    )


def rank(gradients):
    import torch

    if gradients.shape[1:] != (16, DEPTH, HEADS):
        raise ValueError("Unexpected gate gradients")
    by_role = reduce_cells(gradients).mean(0)
    sign = torch.where(by_role[3] < 0, -1, 1)
    # Favor second-position arithmetic and charge any deterioration on the three other roles.
    priority = by_role[3].abs() + (by_role[:3] * sign).clamp_max(0).sum(0)
    indices = priority.flatten().topk(SELECT).indices.tolist()
    focus = [[k // HEADS, k % HEADS, int(sign.flatten()[k])] for k in indices]
    rng = random.Random(34817)
    offsets = [rng.randrange(1, HEADS) for _ in range(DEPTH)]
    shifted = [[i, (j + offsets[i]) % HEADS, d] for i, j, d in focus]
    # Zeroing a group removes all its heads together. Sum within group before squaring.
    rms = gradients.reshape(-1, DEPTH, KV, FAN).sum(-1).square().mean(0).sqrt()
    drop = rms.argsort(dim=1, stable=True)[:, :2].tolist()
    return {
        "focus": focus,
        "shift": shifted,
        "reverse": [[i, j, -d] for i, j, d in focus],
        "trim": drop,
        "sample": [sorted(rng.sample(range(KV), 2)) for _ in range(DEPTH)],
    }


def coefficients(plan, arm, device):
    import torch

    gates = torch.ones(DEPTH, 1, HEADS, device=device)
    if arm in ("trim", "sample"):
        if len(plan[arm]) != DEPTH:
            raise ValueError("Expected choices at every layer")
        for i, pair in enumerate(plan[arm]):
            if len(set(pair)) != 2 or len(pair) != 2 or not set(pair) <= set(range(KV)):
                raise ValueError("Invalid groups")
            for g in pair:
                gates[i, 0, g * FAN : (g + 1) * FAN] = 0
    else:
        edits = plan[arm]
        if len(edits) != SELECT or len({(i, j) for i, j, _ in edits}) != SELECT:
            raise ValueError("Duplicate or missing edit")
        for i, j, d in edits:
            if i not in range(DEPTH) or j not in range(HEADS) or d not in (-1, 1):
                raise ValueError("Bad edit")
            gates[i, 0, j] += d * STEP
    return gates


def gradients(engine, data):
    import torch

    results = []
    for b in data:
        gates = torch.ones(
            DEPTH, len(CELLS), HEADS, device=b[0].device, requires_grad=True
        )
        with gated(layers_of(engine), gates):
            ll = forward(engine, b)
            (values,) = torch.autograd.grad(ll.sum(), gates)
        results.append(values.detach().permute(1, 0, 2).float())
    return torch.stack(results)


def identities(seed):
    return {
        "source": read(LAB / source(seed) / "export.json")["digest"],
        "seed": seed,
        "map": protocol("map"),
        "replicate": protocol("replicate"),
        "step": STEP,
        "count": SELECT,
    }


def measure(engine, data):
    import torch

    return reduce_cells(torch.stack([forward(engine, b) for b in data]))


def inspect(engine, seed):
    import torch

    engine.model.requires_grad_(False)
    train = prepare(engine.tok, "map")
    replication = prepare(engine.tok, "replicate")
    baseline = measure(engine, replication)
    directions = gradients(engine, train)
    proposed = rank(directions)
    selected = (
        proposed
        if seed == SEEDS[0]
        else read(ROOT / str(SEEDS[0]) / "scan.json")["selected"]
    )
    print("Selected", selected["focus"], flush=True)
    arms = {}
    with torch.no_grad():
        for arm in selected:
            values = coefficients(selected, arm, "cuda")
            with gated(layers_of(engine), values):
                actual = measure(engine, replication)
            if not torch.equal(baseline, measure(engine, replication)):
                raise RuntimeError("Gates did not roll back")
            change = actual - baseline
            prediction = reduce_cells(
                (directions * (values[:, 0] - 1)).sum((-1, -2))
            ).mean(0)
            print(arm, prediction.tolist(), change.mean(0).tolist(), flush=True)
            arms[arm] = {"predicted": prediction.tolist(), "measured": change.tolist()}
    return {
        "selected": selected,
        "proposed": proposed,
        "baseline": baseline.tolist(),
        "arms": arms,
        "gradients": directions.tolist(),
    }


def run(seed):
    engine, identity = load_checked(source(seed))
    meta = identities(seed)
    if identity != meta["source"]:
        raise RuntimeError("Source changed")
    output = inspect(engine, seed)
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Source weights changed")
    write(ROOT / str(seed) / "scan.json", {**meta, **output})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
