"""Fit search actions, compare with answer-only controls and test prior reasoning for losses."""

import argparse
import json
import random
from collections import Counter

from challenge import challenge
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import ROOT, cases, curriculum, measure, write
from skills_probe import LAB, digest, evaluate, load_engine
from training_sets import sets
from transfer import fit

BASE = "from_nemotron"
ARMS = (
    "baseline",
    "program",
    "varied",
    "answers",
    "teacher",
    "verified",
    "guided",
    "guided_verified",
)


def vary_correction(item):
    index = int(item["uid"].split("-")[1])
    phrases = (
        "Correction replaces A with ",
        "Update for A, now ",
        "The corrected A figure is ",
        "A has been revised to ",
        "Final measurement of A equals ",
        "New value of A is ",
        "A was changed to ",
        "After retesting A became ",
    )
    # Keep corrections identical across the two linked cases, independently of which choice wins.
    text = item["user"].replace(
        phrases[0], phrases[(index // 2 + 3 * (index % 2)) % len(phrases)]
    )
    return {**item, "user": text}


def teaching(arm, seed, rows, outputs):
    if outputs["digest"] != digest(rows):
        raise ValueError("Training prompts or targets changed")
    actions = outputs["rows"]
    pairs = []
    for item, pred in zip(rows, actions, strict=True):
        if item["uid"] != pred["uid"]:
            raise ValueError("Training row mismatch")
        text = pred["text"].strip()
        if pred["done"] and text:
            good = text.casefold() == item["gold"].casefold()
            if pred["verified"] != good:
                raise ValueError("Verification mismatch")
            pairs.append((item, text, good))
    if arm in ("teacher", "guided"):
        data = [{**item, "gold": text} for item, text, _ in pairs]
    elif arm in ("verified", "guided_verified"):
        data = [{**item, "gold": text} for item, text, good in pairs if good]
    elif arm == "answers":
        data = [item for item, _, _ in pairs if item["kind"] == "answer"]
    elif arm == "varied":
        data = [vary_correction(item) for item, _, _ in pairs]
    elif arm == "program":
        data = [item for item, _, _ in pairs]
    else:
        raise ValueError(arm)
    if not data:
        raise ValueError(f"No eligible examples for {arm}")
    # Equal training examples and optimizer steps, including when a supervised subset is smaller.
    rng = random.Random(seed + 17)
    return (data * (len(pairs) // len(data))) + rng.sample(data, len(pairs) % len(data))


def train(a):
    import torch

    torch.manual_seed(a.seed)
    out = LAB / a.label
    if out.exists():
        raise FileExistsError(out)
    demos = json.loads(
        (
            ROOT
            / (
                "strong-demonstrations.json"
                if a.arm.startswith("guided")
                else "demonstrations.json"
            )
        ).read_text()
    )
    rows = teaching(a.arm, a.seed, curriculum(cases("fit")), demos)
    out.mkdir(parents=True)
    kinds = Counter(r["kind"] for r in rows)
    print("Training", a.label, len(rows), kinds, flush=True)
    write(
        out / "training.json",
        {
            "settings": vars(a),
            "fit_digest": digest(rows),
            "unique": len({r["uid"] for r in rows}),
            "kinds": kinds,
            "total": len(rows),
        },
    )
    engine = load_engine(BASE)
    engine.model.requires_grad_(False)
    merges = fit(engine, rows, a)
    for merge in merges:
        merge(a.scale)
    del merge, merges
    with torch.no_grad():
        measure(engine, cases("dev"), out / "before-reload.json")
        store(engine, out)


def validate(a):
    name = BASE if a.arm == "baseline" else a.label
    engine = load_engine(name)
    assert (
        fingerprint(engine.model)
        == json.loads((LAB / name / "export.json").read_text())["digest"]
    )
    out = ROOT / a.label
    for split in a.parts:
        if split in ("dev", "test", "confirm", "blind"):
            path = out / f"{split}.json"
            measure(engine, cases(split), path)
            if split == "dev" and a.arm != "baseline":
                assert json.loads(path.read_text()) == json.loads(
                    (LAB / name / "before-reload.json").read_text()
                )
        elif split == "pairs":
            evaluate(engine, challenge(), out / "pairs.json")
        elif split == "previous":
            evaluate(engine, sets()["test"], out / "previous.json")
        elif split == "archive":
            from audit import audit_inputs
            from core_eval import run_tasks, summarize

            results = run_tasks(engine, audit_inputs())
            print("Archive", summarize(results), flush=True)
            write(out / "archive.json", {"rows": results})
        else:
            raise ValueError(split)


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=1917)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--parts", nargs="+", default=["dev", "test", "pairs", "previous"])
    p.add_argument("--validate", action="store_true")
    a = p.parse_args()
    a.label = f"iq_{a.arm}_{a.seed}"
    if a.validate or a.arm == "baseline":
        validate(a)
    else:
        train(a)
