"""Recover a sliced dense model from cached parent predictions. No auxiliary network at inference."""

import argparse
import json
import math
import time
from pathlib import Path

from core_calibration import ROOT, packed, path
from core_eval import evaluate, problems
from core_fit import edit, get_grams, layers_of, loss, remember
from infer import Student
from surgery import export


def paired_loss(hidden, target, head, samples):
    import torch
    import torch.nn.functional as F

    h = hidden.flatten(0, 1)
    gold = target.flatten(0, 1)
    with torch.no_grad():
        y = head(gold[samples]).float()
        probs = y.softmax(-1)
        target_entropy = (probs * y.log_softmax(-1)).sum(-1).mean()
    pred = head(h[samples]).float()
    kl = target_entropy - (probs * pred.log_softmax(-1)).sum(-1).mean()
    mse = F.mse_loss(h.float(), gold.float()) / gold.float().square().mean().clamp_min(
        1e-9
    )
    return kl, mse


def recover_global(engine, tokens, teacher, dev, lr, out):
    import torch
    import torch.nn.functional as F
    from torch import nn

    # Keep FP32 master weights while doing products in BF16. Only the down
    # projections change, already part of the smaller model.
    class FitLinear(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.weight = nn.Parameter(linear.weight.detach().float())

        def forward(self, x):
            return F.linear(x, self.weight.to(x.dtype))

    backbone = engine.model.model.language_model
    layers = layers_of(engine)
    original = [l.mlp.down_proj for l in layers]
    params = []
    for layer, linear in zip(layers, original, strict=True):
        layer.mlp.down_proj = FitLinear(linear)
        params.append(layer.mlp.down_proj.weight)
    optim = torch.optim.AdamW(
        params, lr=lr, betas=(0.9, 0.98), weight_decay=0.0, fused=True
    )
    batches = torch.randperm(len(tokens), device=tokens.device).split(8)
    start = time.monotonic()
    try:
        for i, idx in enumerate(batches, 1):
            phase = i / len(batches)
            rate = (
                lr * min(1.0, i / 5) * (0.1 + 0.9 * (1 + math.cos(phase * math.pi)) / 2)
            )
            optim.param_groups[0]["lr"] = rate
            optim.zero_grad(set_to_none=True)
            h = backbone(input_ids=tokens[idx], use_cache=False).last_hidden_state
            picks = torch.randperm(h.size(0) * h.size(1), device=h.device)[:512]
            kl, mse = paired_loss(h, teacher[idx], engine.model.lm_head, picks)
            objective = kl + 0.5 * mse
            objective.backward()
            grad = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            if i in (1, 4) or i % 16 == 0 or i == len(batches):
                with torch.no_grad():
                    losses = loss(engine, dev)
                data = {
                    "step": i,
                    "nll": sum(losses) / len(losses),
                    "train_kl": kl.item(),
                    "hidden_error": mse.item(),
                    "gradient_norm": grad.item(),
                    "lr": rate,
                    "seconds": round(time.monotonic() - start, 2),
                }
                print(json.dumps(data), flush=True)
                with (out / "progress.jsonl").open("a") as f:
                    print(json.dumps(data), file=f)
    finally:
        for layer, linear, w in zip(layers, original, params, strict=True):
            linear.weight.data.copy_(w.detach().to(linear.weight.dtype))
            layer.mlp.down_proj = linear


def main(args):
    import torch

    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "progress.jsonl").exists():
        raise FileExistsError("Select an unused run directory")
    engine = Student(kernels=False, direct=True)
    engine.model.requires_grad_(False)
    inputs = problems("dev", 32)
    dev = packed(engine.tok, "dev", 16).to("cuda")
    train = packed(engine.tok, "fit", args.blocks, args.seed).to("cuda")
    start = time.monotonic()
    with torch.no_grad():
        model = engine.model.model.language_model
        evaluate(engine, inputs, dev, out / "parent.json")
        teacher = torch.cat(
            [
                model(input_ids=x, use_cache=False).last_hidden_state
                for x in train.split(16)
            ]
        )
        print(
            "Teacher states cached in",
            round(time.monotonic() - start, 1),
            "seconds",
            flush=True,
        )
        grams = get_grams(engine, "student", 436, 256)
        sensitivity = torch.load(
            path("student", 436, 256) / "sensitivity.pt", weights_only=True
        )
        chosen = edit(
            engine,
            remember(engine),
            grams,
            args.width,
            args.rule,
            args.damping,
            436,
            sensitivity,
        )
        torch.save(chosen.cpu(), out / "channels.pt")
        del grams
        evaluate(engine, inputs, dev, out / "sliced.json")
    recover_global(engine, train, teacher, dev, args.lr, out)
    with torch.no_grad():
        evaluate(engine, inputs, dev, out / "final.json")
        if args.export:
            export(engine, out / "model", args.width)


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=436)
    p.add_argument("--width", type=int, default=7040)
    p.add_argument("--rule", default="mix")
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--damping", type=float, default=0.15)
    p.add_argument("--out", type=Path, default=ROOT / "recovery-7040")
    p.add_argument("--export", action="store_true")
    main(p.parse_args())
