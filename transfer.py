"""Fit answer-only low-rank updates on a narrowed dense model, then merge."""

import argparse
import json
import math
import random
import time
from pathlib import Path

from core_calibration import ROOT, packed, path
from core_eval import evaluate, problems
from core_fit import backbone_of, edit, get_grams, layers_of, remember
from demonstrations import curriculum
from infer import Student
from surgery import export


def verified_rows(rows):
    gold = {r["uid"]: r for r in curriculum(len(rows))}
    if len({r["uid"] for r in rows}) != len(gold):
        raise ValueError("Repeated or missing example")
    for row in rows:
        if any(row[k] != v for k, v in gold[row["uid"]].items()):
            raise ValueError("Teacher example disagrees with generator")
    return [r for r in rows if r["verified"] and not r["truncated"]]


def vary_order(rows, seed):
    """Change sentence order only within statements. Keep the question and answer."""
    rng = random.Random(seed)
    result = []
    for r in rows:
        if r["kind"] in ("missing", "record"):
            n = 2 if r["kind"] == "missing" else 3
            *statements, question = r["user"].split(". ", n)
            if len(statements) != n:
                raise ValueError("Unexpected record format")
            rng.shuffle(statements)
            if statements[0].startswith("Another airport,"):
                statements[0] = statements[0].replace(
                    "Another airport,", "An airport,", 1
                )
            r = {**r, "user": ". ".join([*statements, question])}
        result.append(r)
    return result


def encode(tok, row):
    prompt = (
        tok.apply_chat_template(
            [
                {"role": "system", "content": row["system"]},
                {"role": "user", "content": row["user"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        + "[THINK][/THINK]Response:"
    )
    prefix = tok.encode(prompt, add_special_tokens=False)
    target = tok.encode(" " + row["gold"], add_special_tokens=False) + [
        tok.eos_token_id
    ]
    return prefix, target


def batch(examples, pad, device):
    import torch

    # Right padding can't affect earlier tokens under causal attention.
    size = max(len(x) + len(y) - 1 for x, y in examples)
    tokens = torch.full((len(examples), size), pad, dtype=torch.long)
    positions = []
    for i, (x, y) in enumerate(examples):
        seq = x + y[:-1]
        tokens[i, : len(seq)] = torch.tensor(seq)
        positions.extend((i, len(x) - 1 + j, v) for j, v in enumerate(y))
    return tokens.to(device), torch.tensor(positions, device=device).T


def low_rank(linear, rank, gain=2, *, handles=None):
    import torch
    import torch.nn.functional as F
    from torch import nn

    w = linear.weight
    a = nn.Parameter(torch.empty(rank, w.shape[1], device=w.device))
    b = nn.Parameter(torch.zeros(w.shape[0], rank, device=w.device))
    nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def update(module, args, output):
        x = args[0]
        return output + gain * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

    handle = linear.register_forward_hook(update)
    if handles is not None:
        handles.append(handle)

    @torch.no_grad()
    def merge(scale=1.0):
        handle.remove()
        # Keep an immutable baseline so a sweep never accumulates changes.
        linear.weight = nn.Parameter(
            (w.float() + (scale * gain) * (b @ a)).to(w.dtype), requires_grad=False
        )

    return (a, b), merge


def soft_loss(logits, reference, temperature=2.0):
    import torch.nn.functional as F

    return (
        F.kl_div(
            F.log_softmax(logits.float() / temperature, dim=-1),
            F.softmax(reference.detach().float() / temperature, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )


def fit(
    engine,
    rows,
    args,
    *,
    adapter_layers=None,
    guide=None,
    action_loss=None,
    down_only=False,
    token_loss=None,
    extra_adapters=(),
    encoder=None,
):
    import torch
    import torch.nn.functional as F

    params, merges = [], []
    for pair, merge in extra_adapters:
        params.extend(pair)
        merges.append(merge)
    for layer in layers_of(engine) if adapter_layers is None else adapter_layers:
        projections = (
            [layer.mlp.down_proj]
            if down_only
            else [layer.self_attn.q_proj, layer.self_attn.v_proj]
        )
        for proj in projections:
            pair, merge = low_rank(proj, args.rank)
            params.extend(pair)
            merges.append(merge)
    print(
        "Trainable", sum(p.numel() for p in params), "examples", len(rows), flush=True
    )
    opt = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.98), weight_decay=0.0, fused=True
    )
    model = backbone_of(engine)
    encode_row = encode if encoder is None else encoder
    data = [(i, encode_row(engine.tok, row)) for i, row in enumerate(rows)]
    random.Random(args.seed).shuffle(data)
    steps = math.ceil(len(data) / args.batch)
    start = time.monotonic()
    for step, j in enumerate(range(0, len(data), args.batch), 1):
        ids, items = zip(*data[j : j + args.batch], strict=True)
        tokens, (indices, pos, labels) = batch(items, engine.tok.pad_token_id, "cuda")
        opt.param_groups[0]["lr"] = (
            args.lr
            * min(1, step / 4)
            * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        )
        opt.zero_grad(set_to_none=True)
        h = model(input_ids=tokens, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(h[indices, pos])
        loss = F.cross_entropy(logits.float(), labels)
        if token_loss is not None:
            loss = loss + token_loss(ids, logits, labels)
        if action_loss is not None:
            starts = torch.ones_like(indices, dtype=torch.bool)
            starts[1:] = indices[1:] != indices[:-1]
            loss = loss + action_loss(ids, logits[starts], labels[starts])
        if guide is not None:
            with torch.no_grad():
                target = backbone_of(guide)(
                    input_ids=tokens, use_cache=False
                ).last_hidden_state
                reference = guide.model.lm_head(target[indices, pos])
            loss = 0.5 * loss + 0.5 * soft_loss(logits, reference)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 10 == 0 or step == steps:
            print(
                step,
                steps,
                "loss",
                loss.item(),
                "norm",
                norm.item(),
                "time",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    return merges


def run(args):
    import torch

    if args.full_control and (args.width != 9216 or args.scales != [1.0]):
        raise ValueError("Control must use the full width and full update")
    torch.manual_seed(args.seed)
    rows = verified_rows(json.loads(args.teacher.read_text()))
    if args.vary_order:
        rows = vary_order(rows, args.seed)
    if args.pairs:
        from contrast import paired_examples

        rows.extend(paired_examples(args.pairs))
    if not rows:
        raise ValueError("No verified examples")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    engine = Student(kernels=False, direct=True)
    engine.model.requires_grad_(False)
    inputs = problems("dev", 32)
    dev = packed(engine.tok, "dev", 16).to("cuda")
    with torch.no_grad():
        if args.width != 9216:
            ids = edit(
                engine,
                remember(engine),
                get_grams(engine, "student", 436, 256),
                args.width,
                args.rule,
                0.15,
                436,
                torch.load(
                    path("student", 436, 256) / "sensitivity.pt", weights_only=True
                ),
            )
            torch.save(ids.cpu(), args.out / "channels.pt")
        evaluate(engine, inputs, dev, args.out / "sliced.json")
    merges = fit(engine, rows, args)
    best = None
    with torch.no_grad():
        for scale in args.scales:
            for merge in merges:
                merge(scale)
            name = "merged" if scale == 1.0 else f"merged-{scale}"
            score = evaluate(engine, inputs, dev, args.out / f"{name}.json")
            counts = score["correct"]
            eligible = (
                score["nll"] <= 2.57801
                and counts["reason"] >= 12
                and counts["both"] >= 30
                and min(counts["missing"], counts["search"]) >= 31
                and score["truncated"] <= 6
            )
            print("Development screen", eligible, flush=True)
            if eligible or args.full_control:
                rank = (
                    sum(counts[k] for k in ("reason", "both", "missing", "search")),
                    -scale,
                )
                if best is None or rank > best[0]:
                    best = rank, scale
        if best is not None:
            (args.out / "selected.json").write_text(json.dumps({"scale": best[1]}))
            print("Selected", best[1], flush=True)
            if args.export:
                for merge in merges:
                    merge(best[1])
                export(engine, args.out / "model", args.width)


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=771)
    p.add_argument("--width", type=int, default=8352)
    p.add_argument("--rule", default="fisher")
    p.add_argument("--scales", nargs="+", type=float, default=[1.0])
    p.add_argument("--vary-order", action="store_true")
    p.add_argument(
        "--full-control",
        action="store_true",
        help="Always evaluate the prespecified full-width control, regardless of development performance",
    )
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--teacher", type=Path, default=ROOT / "teachers" / "dense-1280.json"
    )
    p.add_argument("--export", action="store_true")
    run(p.parse_args())
