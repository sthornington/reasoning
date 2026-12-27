"""Turn fitted gains into standalone dense weights, verify reload and restore source."""

import argparse

from argument_map import batches, gains, measure, meta
from argument_study import ARMS, ROOT, initial, model
from binding_probe import SPAN
from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read


def spec(seed, arm):
    scan = read(ROOT / str(seed) / "scan.json")
    if scan["meta"] != meta(seed) or arm not in ARMS:
        raise RuntimeError("Changed gain fit")
    return {
        "model": scan["meta"]["source"],
        "seed": seed,
        "arm": arm,
        "scan": digest(scan),
        "edit": scan["arms"][arm]["edit"],
    }


def scale_weight(w, factors, span=SPAN):
    import torch
    from torch import nn

    if factors.ndim != 1 or factors.numel() * span != w.shape[1]:
        raise ValueError("Unaligned output columns")
    value = (w.float() * factors.repeat_interleave(span)).to(w.dtype)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite weights")
    return nn.Parameter(value, requires_grad=False)


def run(seed, arm):
    import torch

    recipe = spec(seed, arm)
    engine, fp = load_checked(initial(seed))
    if fp != recipe["model"]:
        raise RuntimeError("Changed source")
    layers = layers_of(engine)
    engine.model.requires_grad_(False)
    stuff = gains(recipe["edit"], "cuda")
    old = {i: layers[i].self_attn.o_proj.weight for i, _, _ in recipe["edit"]}
    name = model(seed, arm)
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    with torch.no_grad():
        try:
            for i, w in old.items():
                layers[i].self_attn.o_proj.weight = scale_weight(w, stuff[i, 0])
            check = measure(engine, batches(engine.tok, "replicate"))
            store(engine, tmp)
            export = read(tmp / "export.json")
            original = read(LAB / initial(seed) / "export.json")
            if (
                any(export[k] != original[k] for k in ("bytes", "parameters"))
                or export["digest"] == fp
            ):
                raise RuntimeError("Changed shape or ineffective edit")
            write(
                tmp / "validation.json",
                {"digest": export["digest"], "scores": check.tolist()},
            )
        finally:
            for i, w in old.items():
                layers[i].self_attn.o_proj.weight = w
            if fingerprint(engine.model) != fp:
                raise RuntimeError("Parameter rollback failed")
    write(tmp / "argument.json", recipe)
    tmp.rename(LAB / name)


def verify(name, engine, fp):
    import torch

    _, seed, arm = name.split("_")
    if read(LAB / name / "argument.json") != spec(int(seed), arm):
        raise RuntimeError("Incorrect argument edit")
    with torch.no_grad():
        score = measure(engine, batches(engine.tok, "replicate"))
    if read(LAB / name / "validation.json") != {"digest": fp, "scores": score.tolist()}:
        raise RuntimeError("Reload contrast mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=ARMS)
    args = p.parse_args()
    run(args.seed, args.arm)
