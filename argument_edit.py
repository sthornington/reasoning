"""Turn fitted gains into standalone dense weights, verify reload and restore source."""

import argparse

import argument_map
import stop_map
from argument_map import gains
from argument_study import ARMS, COMPOSE, STOP, initial, model
from binding_probe import SPAN
from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import SEEDS, read


def analysis(arm):
    return stop_map if arm in STOP else argument_map


def validate(engine, arm):
    module = analysis(arm)
    return module.measure(engine, module.batches(engine.tok, "replicate"))


def spec(seed, arm):
    module = analysis(arm)
    scan = read(module.ROOT / str(seed) / "scan.json")
    if scan["meta"] != module.meta(seed) or arm not in ARMS:
        raise RuntimeError("Changed gain fit")
    info = {
        "model": scan["meta"]["source"],
        "seed": seed,
        "arm": arm,
        "scan": digest(scan),
        "edit": scan["arms"][COMPOSE.get(arm, arm)]["edit"],
    }
    if arm in COMPOSE:
        base = model(seed, "stop")
        prior = spec(seed, "stop")
        standalone = spec(seed, COMPOSE[arm])
        if (
            prior["model"] != info["model"]
            or read(LAB / base / "argument.json") != prior
            or read(LAB / model(seed, COMPOSE[arm]) / "argument.json") != standalone
        ):
            raise ValueError("Incompatible single edits")
        info.update(
            base=base,
            model=read(LAB / base / "export.json")["digest"],
            stop=digest(prior),
        )
    return info


def measurements(engine, arm, fp):
    values = {"digest": fp, "scores": validate(engine, arm).tolist()}
    if arm in COMPOSE:
        values["boundary"] = validate(engine, "stop").tolist()
    return values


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
    base = recipe.get("base", initial(seed))
    engine, fp = load_checked(base)
    if fp != recipe["model"]:
        raise RuntimeError("Changed source")
    if arm in COMPOSE:
        verify(base, engine, fp)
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
            check = measurements(engine, arm, fingerprint(engine.model))
            store(engine, tmp)
            export = read(tmp / "export.json")
            original = read(LAB / base / "export.json")
            if (
                any(export[k] != original[k] for k in ("bytes", "parameters"))
                or export["digest"] == fp
                or export["digest"] != check["digest"]
            ):
                raise RuntimeError("Changed shape or ineffective edit")
            write(tmp / "validation.json", check)
        finally:
            for i, w in old.items():
                layers[i].self_attn.o_proj.weight = w
            if fingerprint(engine.model) != fp:
                raise RuntimeError("Parameter rollback failed")
            if arm in COMPOSE:
                verify(base, engine, fp)
    write(tmp / "argument.json", recipe)
    tmp.rename(LAB / name)


def verify(name, engine, fp):
    import torch

    _, seed, arm = name.split("_")
    if read(LAB / name / "argument.json") != spec(int(seed), arm):
        raise RuntimeError("Incorrect argument edit")
    with torch.no_grad():
        check = measurements(engine, arm, fp)
    if read(LAB / name / "validation.json") != check:
        raise RuntimeError("Reload contrast mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("arm", choices=ARMS)
    args = p.parse_args()
    run(args.seed, args.arm)
