"""Fit physically narrower feed-forward blocks to frozen dense parent outputs."""

import argparse
import json
import time
from pathlib import Path

from core_calibration import ROOT, packed, path
from download import MODELS
from infer import Student
from surgery import export


def backbone_of(engine):
    model = engine.model.model
    return getattr(model, "language_model", model)


def layers_of(engine):
    return backbone_of(engine).layers


def remember(engine):
    return [
        (
            l.mlp.gate_proj.weight.detach(),
            l.mlp.up_proj.weight.detach(),
            l.mlp.down_proj.weight.detach(),
        )
        for l in layers_of(engine)
    ]


def assign(layer, tensors):
    import torch

    for name, matrix in zip(
        ("gate_proj", "up_proj", "down_proj"), tensors, strict=True
    ):
        block = getattr(layer.mlp, name)
        block.weight = torch.nn.Parameter(matrix, requires_grad=False)
        block.out_features, block.in_features = matrix.shape
    layer.mlp.intermediate_size = tensors[0].shape[0]


def restore(engine, originals):
    for l, w in zip(layers_of(engine), originals, strict=True):
        assign(l, w)


def recover(weight, gram, keep, damping):
    """Solve the ridge normal equations for just the missing contribution."""
    import torch

    w = weight[:, keep].contiguous()
    if damping is None or len(keep) == weight.shape[1]:
        return w
    missing = torch.ones(weight.shape[1], device=keep.device, dtype=torch.bool)
    missing[keep] = False
    lost = torch.arange(len(missing), device=keep.device)[missing]
    rows = gram.index_select(0, keep)
    normal = rows.index_select(1, keep)
    # Regularize in standardized feature coordinates, plus a floor for dead units.
    diag = normal.diagonal()
    diag.add_(diag.clamp_min(0.01 * diag.mean()).mul(damping)).add_(1e-10)
    chol = torch.linalg.cholesky(normal)
    rhs = rows.index_select(1, lost)
    beta = torch.cholesky_solve(rhs, chol)
    update = weight.index_select(1, lost).float() @ beta.T
    return (w.float() + update).to(weight.dtype)


def pick(weight, gram, width, rule, seed, sensitivity=None):
    import torch

    if rule == "random":
        return (
            torch.randperm(
                gram.shape[0], generator=torch.Generator().manual_seed(seed)
            )[:width]
            .sort()
            .values.to(gram.device)
        )
    score = gram.diagonal() * weight.float().square().sum(0)
    if rule in ("fisher", "mix", "chat"):
        if sensitivity is None:
            raise ValueError("Sensitivity statistics required")
        prose, dialogue = sensitivity.to(weight.device)
        # Normalize the two prompt populations independently within a layer.
        fisher = prose / prose.mean() + dialogue / dialogue.mean()
        if rule == "chat":
            fisher = dialogue
        score = fisher if rule != "mix" else score * fisher
    elif rule != "energy":
        raise ValueError(rule)
    return score.topk(width).indices.sort().values


def edit(engine, originals, grams, width, rule, damping, seed, sensitivity=None):
    import torch

    selections = []
    for i, (l, (gate, up, down), gram) in enumerate(
        zip(layers_of(engine), originals, grams, strict=True)
    ):
        keep = pick(
            down,
            gram,
            width,
            rule,
            seed + i,
            None if sensitivity is None else sensitivity[:, i],
        )
        updated = recover(down, gram, keep, damping)
        if not torch.isfinite(updated).all():
            raise ValueError("Nonfinite weight")
        assign(l, (gate.index_select(0, keep), up.index_select(0, keep), updated))
        selections.append(keep)
    return torch.stack(selections)


def loss(engine, blocks):
    import torch

    values = []
    for batch in blocks.split(4):
        logits = engine.model(input_ids=batch, use_cache=False).logits[:, :-1]
        per_token = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), batch[:, 1:], reduction="none"
        )
        values.extend(per_token.mean(1).tolist())
        del logits
    return values


def get_grams(engine, role, seed, blocks):
    import torch

    directory = path(role, seed, blocks)
    meta = json.loads((directory / "complete.json").read_text())
    if (
        tuple(meta["model"]) != MODELS[role]
        or meta["blocks"] != blocks
        or meta["seed"] != seed
    ):
        raise ValueError("Calibration metadata does not match proposed experiment")
    return [
        torch.load(directory / f"{i}.pt", weights_only=True, mmap=True).to("cuda")
        for i, _ in enumerate(layers_of(engine))
    ]


def ntext(engine):
    if not hasattr(engine.model.model, "language_model"):
        return engine.model.num_parameters()
    model = engine.model.model.language_model
    n = sum(p.numel() for p in model.parameters())
    if engine.model.lm_head.weight is not model.embed_tokens.weight:
        n += engine.model.lm_head.weight.numel()
    return n


def run(engine, a):
    import torch

    t = time.monotonic()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    original = remember(engine)
    dev = packed(engine.tok, "dev", 16).to("cuda")
    ref = ntext(engine)
    full = original[0][0].shape[0]

    def report(label, fit_time=0):
        values = loss(engine, dev)
        data = {
            "variant": label,
            "text_parameters": ntext(engine),
            "removed": 1 - ntext(engine) / ref,
            "fit_seconds": round(fit_time, 2),
            "nll": sum(values) / len(values),
            "elapsed": round(time.monotonic() - t, 1),
        }
        print(json.dumps(data), flush=True)
        data["losses"] = values
        (out / f"{label}.json").write_text(json.dumps(data, indent=2))
        return data

    base = report("parent")
    grams = get_grams(engine, a.role, a.seed, a.blocks)
    print("Moments loaded", round(time.monotonic() - t, 1), flush=True)
    sens = path(a.role, a.seed, a.blocks) / "sensitivity.pt"
    sensitivity = torch.load(sens, weights_only=True) if sens.exists() else None
    for j, spec in enumerate(a.variants):
        rule, width, damping = spec.split(":")
        width = int(width)
        if not 0 < width <= full:
            raise ValueError("Invalid intermediate size")
        start = time.monotonic()
        ids = edit(
            engine,
            original,
            grams,
            width,
            rule,
            None if damping == "none" else float(damping),
            a.seed,
            sensitivity,
        )
        torch.cuda.synchronize()
        label = spec.replace(":", "-")
        data = report(label, time.monotonic() - start)
        if width == full and data["losses"] != base["losses"]:
            raise ValueError("Failed full-width control")
        torch.save(ids.cpu(), out / f"{label}.pt")
        if a.export and j == len(a.variants) - 1:
            engine.set_kernels(False)
            export(engine, out / label, width)
        restore(engine, original)


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "energy:9216:none",
            "energy:8640:none",
            "energy:8640:0.15",
            "energy:8928:0.15",
            "energy:8064:0.15",
            "energy:6912:0.15",
            "random:8640:0.15",
        ],
    )
    p.add_argument("--role", default="student")
    p.add_argument("--seed", type=int, default=436)
    p.add_argument("--blocks", type=int, default=256)
    p.add_argument("--out", type=Path, default=ROOT / "screen")
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    with torch.no_grad():
        run(Student(kernels=True, role=a.role), a)
