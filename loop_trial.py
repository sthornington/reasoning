"""Repeat a six-layer window with shared weights, a separate cache per visit and a residual gate."""

import argparse
import copy
import json
import random
from contextlib import contextmanager
from types import SimpleNamespace

from core_eval import SYSTEM
from core_fit import backbone_of, layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import cases, curriculum, measure, write
from loop_tasks import OUT, SOURCE, one_token, puzzles
from skills_probe import LAB, digest, evaluate, load_engine
from training_sets import sets
from transfer import batch, encode, fit

STARTS = (4, 10, 16)
SPAN = 6
GAIN = 0.25
SEEDS = (1917, 7093)


def schedule(depth, start, mode):
    if start < 0 or start + SPAN > depth:
        raise ValueError("Layer range")
    plan = [(i, 1.0) for i in range(depth)]
    stop = start + SPAN
    if mode in ("repeat", "full"):
        plan[stop:stop] = [
            (i, GAIN if mode == "repeat" else 1.0) for i in range(start, stop)
        ]
    elif mode == "boost":
        plan[start:stop] = [(i, 1.0 + GAIN) for i in range(start, stop)]
    elif mode != "plain":
        raise ValueError(mode)
    return plan


def visit(layer, index, gain):
    # Each attention invocation must have a unique cache index. Shallow module copies
    # share the projection objects, including their LoRA hooks during fitting.
    block = copy.copy(layer)
    block._modules = layer._modules.copy()
    block.self_attn = copy.copy(layer.self_attn)
    block.self_attn.layer_idx = index
    if gain != 1.0:

        def scale(module, inputs, outputs):
            return inputs[0] + gain * (outputs - inputs[0])

        block._forward_hooks = layer._forward_hooks.copy()
        block.register_forward_hook(scale)
    return block


@contextmanager
def layout(engine, start, mode):
    import torch

    body = backbone_of(engine)
    original = body.layers
    plan = schedule(len(original), start, mode)
    config = body.config
    if config is not engine.model.config or getattr(config, "layer_types", None):
        raise ValueError("This test requires one homogeneous decoder configuration")
    size = config.num_hidden_layers
    if size != len(original):
        raise ValueError("Wrong layer count")
    visits = [visit(original[i], j, gain) for j, (i, gain) in enumerate(plan)]
    try:
        body.layers = torch.nn.ModuleList(visits)
        config.num_hidden_layers = len(visits)
        yield original
    finally:
        body.layers = original
        config.num_hidden_layers = size


def examples(split):
    return [
        {"user": r.prompt, "system": SYSTEM, "gold": r.answer} for r in puzzles(split)
    ]


def lesson():
    rng = random.Random(42798)
    replay = [
        {"system": SYSTEM, "user": r.prompt, "gold": r.answer} for r in sets()["fit"]
    ]
    return (
        examples("fit")
        + rng.sample(replay, 320)
        + rng.sample(curriculum(cases("fit")), 320)
    )


def calibrate(engine):
    import torch
    from torch.nn.functional import cross_entropy

    data = [encode(engine.tok, r) for r in examples("map")]
    if any(len(y) != 2 for _, y in data):
        raise ValueError("Answers must be exactly one letter token and EOS")
    batches = [
        batch(data[i : i + 16], engine.tok.pad_token_id, "cuda")
        for i in range(0, len(data), 16)
    ]

    def loss():
        parts = []
        for tokens, (indices, pos, labels) in batches:
            hidden = backbone_of(engine)(
                input_ids=tokens, use_cache=False
            ).last_hidden_state
            logits = engine.model.lm_head(hidden[indices[::2], pos[::2]])
            parts.append(cross_entropy(logits.float(), labels[::2], reduction="none"))
        return torch.cat(parts)

    with torch.inference_mode():
        baseline = loss()
        scan = []
        for start in STARTS:
            for mode in ("repeat", "boost", "full"):
                with layout(engine, start, mode):
                    costs = loss()
                scan.append({"start": start, "mode": mode, "loss": costs.mean().item()})
                print(scan[-1], flush=True)
        if not torch.equal(baseline, loss()):
            raise RuntimeError("Did not restore initial predictions")
        chosen = min(
            (r for r in scan if r["mode"] == "repeat"), key=lambda r: r["loss"]
        )
        return {
            "baseline": baseline.mean().item(),
            "scan": scan,
            "start": chosen["start"],
            "calibration": digest(puzzles("map")),
        }


def verify_cache(engine):
    import torch

    prefix, answer = encode(engine.tok, examples("map")[0])
    ids = torch.tensor([prefix + answer[:1]], device="cuda")
    with torch.inference_mode():
        model = engine.model
        kv = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1).cache
        cached = model(
            input_ids=ids[:, -1:], cache=kv, use_cache=True, logits_to_keep=1
        ).logits
        whole = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        if any(
            kv.get_seq_length(i) != ids.shape[1] for i in range(len(layers_of(engine)))
        ):
            raise RuntimeError("Cache visit alias")
        if not torch.equal(cached.argmax(-1), whole.argmax(-1)):
            raise RuntimeError("Cache mismatch")
        print(
            "cache visits",
            len(layers_of(engine)),
            "maximum logit delta",
            (cached - whole).abs().max().item(),
            flush=True,
        )


def run(action, mode, seed):
    import torch

    torch.manual_seed(seed)
    spec = OUT / "selection.json"
    label = f"loop_{mode}_{seed}"
    if action == "map":
        engine = load_engine(SOURCE)
        identity = fingerprint(engine.model)
        if identity != json.loads((LAB / SOURCE / "export.json").read_text())["digest"]:
            raise ValueError("Base checkpoint mismatch")
        plan = calibrate(engine)
        with layout(engine, plan["start"], "repeat"):
            verify_cache(engine)
        if identity != fingerprint(engine.model):
            raise RuntimeError("Fingerprint mismatch")
        write(spec, {**plan, "source": identity, "train": digest(lesson())})
        return
    plan = json.loads(spec.read_text())
    start = plan["start"]
    if action == "fit":
        data = lesson()
        if digest(data) != plan["train"]:
            raise RuntimeError("Changed training data")
        engine = load_engine(SOURCE)
        if fingerprint(engine.model) != plan["source"]:
            raise RuntimeError("Base changed")
        engine.model.requires_grad_(False)
        config = SimpleNamespace(seed=seed, rank=8, lr=0.00012, batch=16)
        with layout(engine, start, mode) as original:
            merges = fit(engine, data, config, adapter_layers=original)
        for merge in merges:
            merge()
        path = LAB / (label + ".partial")
        path.mkdir(exist_ok=True)
        store(engine, path)
        write(
            path / "layout.json",
            {"mode": mode, "seed": seed, "plan": plan, "config": vars(config)},
        )
        path.rename(LAB / label)
        return

    base = action == "base"
    which = SOURCE if base else label
    engine = load_engine(which)
    identity = fingerprint(engine.model)
    if identity != json.loads((LAB / which / "export.json").read_text())["digest"]:
        raise RuntimeError("Reload failure")
    if (
        not base
        and json.loads((LAB / which / "layout.json").read_text())["plan"] != plan
    ):
        raise RuntimeError("Changed layout")
    for test in (
        ["plain", "repeat", "boost", "full"]
        if base
        else [mode] + (["plain"] if mode == "repeat" else [])
    ):
        target = OUT / (
            f"base_{test}" if base else label + ("_off" if mode != test else "")
        )
        with layout(engine, start, test):
            verify_cache(engine)
            for split in ("fresh", "confirm"):
                one_token(engine, split, target / f"{split}.json")
            if test == "plain" and base or not base and test == mode:
                path = target / "previous.json"
                if not path.exists():
                    evaluate(engine, sets()["dev"], path)
                measure(engine, cases("dev"), target / "decisions.json")
        if fingerprint(engine.model) != identity:
            raise RuntimeError("Restoration failure")
        write(
            target / "complete.json",
            {
                "identity": identity,
                "layout": test,
                "start": start,
                "seed": seed,
                "visits": len(schedule(26, start, test)),
                "train": plan["train"],
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("map", "base", "fit", "score"))
    parser.add_argument(
        "mode", choices=("plain", "repeat", "boost"), nargs="?", default="plain"
    )
    parser.add_argument("seed", choices=SEEDS, type=int, nargs="?", default=1917)
    args = parser.parse_args()
    run(args.action, args.mode, args.seed)
