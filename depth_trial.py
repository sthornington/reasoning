"""Physically remove transformer layers after measuring each layer on training actions."""

import argparse
import json
import random
from collections import defaultdict

from core_fit import backbone_of, layers_of, ntext
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import ROOT, cases, curriculum, measure, write
from local_archive import SYSTEM
from skills_probe import LAB, evaluate, load_engine
from training_sets import sets
from transfer import batch, encode

MODEL = "iq_program_1917"
OUT = ROOT / "depth"
WIDTHS = (1, 2, 4, 6)


def panel():
    rng = random.Random(7269)
    groups = defaultdict(list)
    for item in curriculum(cases("fit")):
        if item["kind"] == "answer":
            tag = "abstain" if item["gold"] == "UNKNOWN" else "decision"
        else:
            tag = item["kind"]
        groups[tag].append(item)
    for r in sets()["fit"]:
        groups[r.domain].append({"system": SYSTEM, "user": r.prompt, "gold": r.answer})
    return {name: rng.sample(group, 16) for name, group in sorted(groups.items())}


def install(engine, original, omit):
    import torch

    if len(set(omit)) != len(omit) or not set(omit).issubset(range(len(original))):
        raise ValueError("Invalid layer indices")
    body = backbone_of(engine)
    body.layers = torch.nn.ModuleList(
        [l for i, l in enumerate(original) if i not in omit]
    )
    for i, l in enumerate(body.layers):
        l.self_attn.layer_idx = i
    for cfg in (body.config, engine.model.config):
        if getattr(cfg, "layer_types", None):
            if len(set(cfg.layer_types)) != 1:
                raise ValueError("This experiment requires identical layer types")
            cfg.layer_types = [cfg.layer_types[0]] * len(body.layers)
        cfg.num_hidden_layers = len(body.layers)


def log_probs(engine, inputs):
    tokens, (idx, pos, _) = inputs
    hidden = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
    return engine.model.lm_head(hidden[idx, pos]).float().log_softmax(-1)


def calibrate(engine):
    import torch

    params = list(layers_of(engine))
    batches = {
        k: batch(
            [encode(engine.tok, item) for item in rows], engine.tok.pad_token_id, "cuda"
        )
        for k, rows in panel().items()
    }
    ref = {k: log_probs(engine, v) for k, v in batches.items()}
    changes = []
    try:
        for i in range(len(params)):
            install(engine, params, [i])
            costs = {}
            for name, items in batches.items():
                original = ref[name]
                reduced = log_probs(engine, items)
                kl = (original.exp() * (original - reduced)).sum(-1).mean()
                if not torch.isfinite(kl):
                    raise ValueError("Unstable distribution")
                costs[name] = float(kl)
            changes.append({"index": i, "costs": costs, "worst": max(costs.values())})
            print(i, round(changes[-1]["worst"], 6), flush=True)
    finally:
        install(engine, params, [])
    for name, items in batches.items():
        if not torch.equal(ref[name], log_probs(engine, items)):
            raise ValueError("Layer restoration mismatch")
    return sorted(changes, key=lambda row: row["worst"])


def interventions(order):
    yield "unchanged", []
    for n in WIDTHS:
        yield f"ranked_{n}", sorted(order[:n])
    for i in range(3):
        yield (
            f"random_{i}",
            sorted(random.Random(51835 + i).sample(range(len(order)), 4)),
        )
    yield "most_sensitive", [order[-1]]


def run(engine):
    params = list(layers_of(engine))
    path = OUT / "importance.json"
    if not path.exists():
        scores = calibrate(engine)
        write(path, scores)
    order = [row["index"] for row in json.loads(path.read_text())]
    if sorted(order) != list(range(len(params))):
        raise ValueError("Layer count changed")
    dev = sets()["dev"]
    for name, drop in interventions(order):
        out = OUT / name
        install(engine, params, drop)
        print(name, drop, ntext(engine), flush=True)
        write(out / "info.json", {"omitted": drop, "parameters": ntext(engine)})
        if not (out / "reason.json").exists():
            evaluate(engine, dev, out / "reason.json")
        measure(engine, cases("dev"), out / "decision.json")
    # Preselected four-layer cut for export. No test answers enter the choice.
    dest = LAB / "iq_depth22"
    if not (dest / "export.json").exists():
        dest.mkdir(parents=True, exist_ok=True)
        install(engine, params, order[:4])
        store(engine, dest)


def validate(engine):
    out = OUT / "ranked_4"
    assert engine.model.config.num_hidden_layers == len(layers_of(engine)) == 22
    assert ntext(engine) == json.loads((out / "info.json").read_text())["parameters"]
    scores = evaluate(engine, sets()["dev"], out / "reloaded.json")
    assert scores == json.loads((out / "reason.json").read_text())["rows"]
    measure(engine, cases("dev"), out / "check.json")
    assert json.loads((out / "check.json").read_text()) == json.loads(
        (out / "decision.json").read_text()
    )
    print("Reloaded 22-layer student, all development outputs reproduced", flush=True)


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validate", action="store_true")
    a = p.parse_args()
    label = "iq_depth22" if a.validate else MODEL
    engine = load_engine(label)
    with torch.no_grad():
        assert (
            fingerprint(engine.model)
            == json.loads((LAB / label / "export.json").read_text())["digest"]
        )
        if a.validate:
            validate(engine)
        else:
            run(engine)
