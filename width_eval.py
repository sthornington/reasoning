"""Reload dense, narrowed and repaired students. Keep all task families separate."""

import argparse
from dataclasses import asdict
from types import SimpleNamespace

from challenge import challenge
from core_fit import layers_of, ntext
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import cases, measure, write
from loop_tasks import one_token, puzzles
from loop_trial import lesson
from route_transfer import load_checked
from skills_probe import LAB, digest, evaluate
from teacher_report import paired_questions, scores
from training_sets import sets
from transfer import fit
from width_study import ROOT, parent, read


def evaluate_exact(engine, questions, path):
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        evaluate(engine, questions, tmp)
        tmp.replace(path)
    return scores(read(path), questions)


def screen(name, checked=None):
    engine, identity = load_checked(name) if checked is None else checked
    info = read(LAB / name / "export.json")
    dest = ROOT / name
    dest.mkdir(exist_ok=True, parents=True)
    width = engine.model.config.intermediate_size
    layers = layers_of(engine)
    sizes = getattr(engine.model.config, "ffn_widths", [width] * len(layers))
    if (
        ntext(engine) != info["parameters"]
        or round(sum(sizes) / len(layers)) != width
        or any(
            (
                layer.mlp.down_proj.in_features,
                layer.mlp.up_proj.out_features,
                layer.mlp.gate_proj.out_features,
            )
            != (size,) * 3
            for layer, size in zip(layers, sizes, strict=True)
        )
    ):
        raise RuntimeError("Physical checkpoint shape mismatch")
    one_token(engine, "fresh", dest / "fresh.json")
    problems = sets()["dev"]
    earlier = evaluate_exact(engine, problems, dest / "previous.json")
    measure(engine, cases("dev"), dest / "decisions.json")
    archive = read(dest / "decisions.json")
    if archive["digest"] != digest([asdict(r) for r in cases("dev")]):
        raise ValueError("Archive mismatch")
    grounded = {r["uid"]: r["grounded"] for r in archive["rows"]}
    if grounded.keys() != {r.uid for r in cases("dev")}:
        raise ValueError("Archive cases missing")
    questions = puzzles("fresh")
    pairs, _ = paired_questions(questions, scores(read(dest / "fresh.json"), questions))
    result = {
        **info,
        "width": width,
        "reason": sum(earlier.values()),
        "archive": sum(grounded.values()),
        "pairs": sum(pairs.values()),
    }
    if len(set(sizes)) > 1:
        if read(LAB / name / "width.json")["ffn_widths"] != sizes:
            raise RuntimeError("Wrong physical layout")
        result["ffn_widths"] = sizes
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Changed during evaluation")
    print("Screen", name, result, flush=True)
    write(dest / "screen.json", result)


def confirm(name):
    engine, identity = load_checked(name)
    dest = ROOT / name
    if read(dest / "screen.json")["digest"] != identity:
        raise ValueError("Wrong candidate")
    for split in ("route", "route_changed"):
        one_token(engine, split, dest / (split + ".json"))
    evaluate_exact(engine, challenge(), dest / "challenge.json")
    measure(engine, cases("confirm"), dest / "confirm.json")
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Changed during confirmation")
    write(dest / "validated.json", {"digest": identity})


def repair(name, method, seed):
    import torch

    torch.manual_seed(seed)
    engine, identity = load_checked(name)
    engine.model.requires_grad_(False)
    data = lesson()
    args = SimpleNamespace(seed=seed, rank=8, batch=16, lr=0.00012)
    if method == "keys":
        merges = fit(engine, data, args)
    elif method == "soft":
        guide, original = load_checked(parent(seed))
        if original != read(LAB / name / "width.json")["parent"]:
            raise RuntimeError("Guide does not match pre-compression model")
        merges = fit(engine, data, args, guide=guide)
        if fingerprint(guide.model) != original:
            raise RuntimeError("Guide changed during distillation")
        del guide
    else:
        raise ValueError(method)
    for merge in merges:
        merge()
    model = f"{name}_{method}"
    tmp = LAB / (model + ".partial")
    tmp.mkdir(exist_ok=True)
    store(engine, tmp)
    write(
        tmp / "repair.json",
        {
            "source": identity,
            "data": digest(data),
            "seed": seed,
            "method": method,
            "args": vars(args),
        },
    )
    tmp.rename(LAB / model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("screen", "confirm", "keys", "soft"))
    parser.add_argument("model")
    parser.add_argument("seed", nargs="?", type=int)
    args = parser.parse_args()
    if args.action == "screen":
        if not (ROOT / args.model / "screen.json").exists():
            screen(args.model)
    elif args.action == "confirm":
        confirm(args.model)
    else:
        repair(args.model, args.action, args.seed)
