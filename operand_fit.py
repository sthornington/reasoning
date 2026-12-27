"""Distill two teacher digit distributions into six dense MLP down projections."""

import argparse
import random
from types import SimpleNamespace

from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from operand_probe import identities, measure, prepare
from operands import ARMS, ROOT, digit_ids, model, protocol, questions, source, training
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import fit
from width_study import SEEDS, read

TEMPERATURE = 2.0
WEIGHT = 0.25
SETTINGS = {"rank": 8, "lr": 0.00012, "batch": 16}


def recipe(seed, arm):
    scan = read(ROOT / str(seed) / "scan.json")
    if any(scan[k] != v for k, v in identities(seed).items()) or arm not in ARMS:
        raise ValueError("Stale mapping")
    teacher = read(ROOT / "teacher/fit.json")
    if (
        teacher["protocol"] != protocol("fit")
        or teacher["teacher"] != path_for("teacher").name
    ):
        raise ValueError("Stale supervision")
    group = arm if arm in ("random", "late") else "soft"
    sites = scan["selected"][group]
    if len(sites) != 6 or len(set(sites)) != 6 or not set(sites) <= set(range(26)):
        raise ValueError("Bad allocation")
    return {
        "seed": seed,
        "arm": arm,
        "sites": sorted(sites),
        "scan": digest(scan),
        "teacher": digest(teacher),
        "settings": SETTINGS,
        "temperature": TEMPERATURE,
        "weight": WEIGHT,
        "student": scan["student"],
    }


def targets(examples, data, arm, device):
    import torch
    import torch.nn.functional as F

    rows = data["rows"]
    if [r["uid"] for r in rows] != [q.uid for q in examples] or arm not in ARMS:
        raise ValueError("Mismatched examples")
    labels = torch.tensor([[int(d) for d in q.answer] for q in examples], device=device)
    scores = torch.tensor(
        [row["scores"] for row in rows], device=device, dtype=torch.float32
    )
    if scores.shape != (len(rows), 2, 10) or not torch.isfinite(scores).all():
        raise ValueError("Incorrect teacher scores")
    if arm == "keys":
        goals = F.one_hot(labels, 10).float()
    else:
        goals = (scores / TEMPERATURE).softmax(dim=-1)
        if arm == "shuffle":
            # Preserve each correct digit's target distribution at that position.
            other = goals.clone()
            rng = random.Random(705701)
            for pos in range(2):
                for digit in range(10):
                    ids = [
                        i for i, q in enumerate(examples) if int(q.answer[pos]) == digit
                    ]
                    if len(ids) == 1:
                        raise ValueError("A digit class has no shuffle partner")
                    rng.shuffle(ids)
                    if ids:
                        other[ids, pos] = goals[ids[1:] + ids[:1], pos]
            goals = other
    return labels, goals


def loss_function(ids, labels, goals):
    import torch
    import torch.nn.functional as F

    digits = torch.tensor(ids, device=goals.device)

    def extra(indices, logits, correct):
        idx = list(indices)
        if len(correct) != 4 * len(idx) or not torch.equal(
            correct.view(-1, 4)[:, 1:3], digits[labels[idx]]
        ):
            raise ValueError("Digit positions changed")
        dist = logits.view(len(idx), 4, -1)[:, 1:3].index_select(-1, digits).float()
        lp = F.log_softmax(dist / TEMPERATURE, dim=-1)
        return (
            WEIGHT
            * TEMPERATURE**2
            * F.kl_div(lp, goals[idx], reduction="none").sum(-1).mean()
        )

    return extra


def run(seed, arm):
    import torch

    spec = recipe(seed, arm)
    engine, identity = load_checked(source(seed))
    if identity != spec["student"]:
        raise RuntimeError("Wrong source")
    engine.model.requires_grad_(False)
    ids = digit_ids(engine.tok)
    examples = questions("fit")
    labels, goals = targets(examples, read(ROOT / "teacher/fit.json"), arm, "cuda")
    torch.manual_seed(seed)
    layers = [layers_of(engine)[i] for i in spec["sites"]]
    originals = [x.mlp.down_proj.weight for x in layers]
    args = SimpleNamespace(seed=seed, **SETTINGS)
    merges = fit(
        engine,
        [training(q) for q in examples],
        args,
        adapter_layers=layers,
        down_only=True,
        token_loss=loss_function(ids, labels, goals),
    )
    if fingerprint(engine.model) != identity or len(merges) != 6:
        raise RuntimeError("Fit changed original parameters")
    name = model(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    try:
        for merge in merges:
            merge()
        with torch.no_grad():
            probe = measure(engine, prepare(engine.tok, "replicate"))
        store(engine, tmp)
        export = read(tmp / "export.json")
        before = read(LAB / source(seed) / "export.json")
        if (
            any(export[k] != before[k] for k in ("parameters", "bytes"))
            or export["digest"] == identity
        ):
            raise RuntimeError("Unexpected export")
        write(
            tmp / "replicate.json", {"digest": export["digest"], "rows": probe.tolist()}
        )
    finally:
        for layer, old in zip(layers, originals, strict=True):
            layer.mlp.down_proj.weight = old
        if fingerprint(engine.model) != identity:
            raise RuntimeError("Merge failed to roll back")
    write(tmp / "operand.json", spec)
    tmp.rename(LAB / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=ARMS)
    p = parser.parse_args()
    run(p.seed, p.arm)
