"""Project a proposed change away from directions used by held-back arithmetic."""

import argparse

from binding import ROOT, source
from binding_probe import (
    DEPTH,
    HEADS,
    coefficients,
    forward,
    gated,
    gradients,
    identities,
)
from core_fit import layers_of
from host_snapshot import fingerprint
from inquiry import write
from operands import digit_ids, training
from route_transfer import load_checked
from skills_probe import digest
from subtraction import tasks
from transfer import batch, encode
from width_study import SEEDS, read

RIDGE = 0.01


def batches(tok, device="cuda"):
    import torch

    items = tasks("fit")
    if len(items) != 512:
        raise RuntimeError("Changed inventory panel")
    ids = digit_ids(tok)
    blocks = []
    for start in range(0, len(items), 16):
        pairs = []
        for q in items[start : start + 16]:
            x, y = encode(tok, training(q))
            if len(y) != 4 or [ids[int(k)] for k in q.answer] != y[1:3]:
                raise ValueError("Unexpected arithmetic tokens")
            pairs.append((x, y[:3]))
        tokens, (idx, pos, gold) = batch(pairs, tok.pad_token_id, device)
        keep = torch.arange(len(idx), device=device) % 3 != 0
        blocks.append((tokens, idx[keep], pos[keep], gold[keep]))
    return blocks[:16], blocks[16:]


def protect(delta, jacobian, damping=RIDGE):
    import torch

    a = jacobian.reshape(-1, delta.numel()).double()
    d = delta.flatten().double()
    if not torch.isfinite(a).all() or not d.norm() > 0 or not damping > 0:
        raise ValueError("Invalid sensitivity inputs")
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
    gram = a @ a.T
    gram.diagonal().add_(damping)
    corrected = d - a.T @ torch.linalg.solve(gram, a @ d)
    if not corrected.norm() > 1e-10:
        raise RuntimeError("Degenerate projection")
    return (corrected * (d.norm() / corrected.norm())).view_as(delta).to(delta.dtype)


def proposal(seed):
    import torch

    engine, identity = load_checked(source(seed))
    engine.model.requires_grad_(False)
    record = read(ROOT / str(seed) / "scan.json")
    if (
        any(record[k] != v for k, v in identities(seed).items())
        or record["source"] != identity
    ):
        raise RuntimeError("Wrong source")
    discovery, verify = batches(engine.tok)
    jacobian = gradients(engine, discovery).reshape(-1, DEPTH, HEADS)
    initial = coefficients(record["selected"], "focus", "cuda")[:, 0] - 1
    rng = torch.Generator().manual_seed(295039)
    mixed = jacobian.index_select(
        -1, torch.randperm(HEADS, generator=rng).to(jacobian.device)
    )
    projected = protect(initial, jacobian)
    candidates = {
        "focus": initial,
        "half": initial / 2,
        "guard": projected,
        "light": projected / 2,
        "placebo": protect(initial, mixed),
    }

    def values():
        return (
            torch.stack([forward(engine, b) for b in verify]).reshape(64, 2, 2).mean(2)
        )

    measurements = {}
    with torch.no_grad():
        before = values()
        for arm, change in candidates.items():
            if not torch.isfinite(change).all() or (change.abs() >= 1).any():
                raise ValueError("Invalid coefficient")
            with gated(layers_of(engine), 1 + change[:, None, :]):
                diff = values() - before
            if not torch.equal(before, values()):
                raise RuntimeError("Guard rollback failed")
            measurements[arm] = {
                "norm": float(change.norm()),
                "cosine": float(
                    torch.nn.functional.cosine_similarity(
                        change.flatten(), initial.flatten(), dim=0
                    )
                ),
                "linear_rms": float(
                    (jacobian * change).sum((1, 2)).square().mean().sqrt()
                ),
                "measured": diff.tolist(),
                "scales": (1 + change).tolist(),
            }
            print(
                arm, measurements[arm]["linear_rms"], diff.mean(0).tolist(), flush=True
            )
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Failed source rollback")
    write(
        ROOT / str(seed) / "protection.json",
        {
            "source": identity,
            "scan": digest(record),
            "inventory": digest(tasks("fit")),
            "damping": RIDGE,
            "arms": measurements,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    proposal(p.parse_args().seed)
