"""Distill the same 120B decisions into two reasoning checkpoints before filtering."""

import argparse
from types import SimpleNamespace

import contrast_width as width
import depth_fit as depth
import route_shift
from binding_portable import checksum
from core_fit import layers_of
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import fit, low_rank
from width_study import read

ROOT = width.w.BASE / "selective"
SOURCES = {"narrow": width.w.name("unrelated_5120"), "core": width.w.PARENT}
LAYERS = tuple(range(4, 10))
SETTINGS = {"rank": 8, "lr": 0.00035, "epochs": 3, "batch": 12, "seed": 1917}
GAIN = 2


def path(role):
    if role not in SOURCES:
        raise ValueError("Unregistered source")
    return ROOT / (role + ".json")


def spec(role):
    verified = width.checked(read(width.MARKER))
    source = read(LAB / SOURCES[role] / "export.json")
    expected = (
        verified["spec"]["source"]
        if role == "core"
        else verified["models"]["unrelated_5120"]["model"]
    )
    targets = depth.supervision()
    rows = targets["mapped"]
    if source["digest"] != expected or len(rows) != 288 or rows != targets["key"]:
        raise ValueError("Changed source or 120B training panel")
    return {
        "role": role,
        "source": source,
        "teacher": depth.path_for("teacher").name,
        "training": digest(rows),
        "rewrite": route_shift.description(rows, "permuted"),
        "layers": list(LAYERS),
        "settings": SETTINGS,
        "gain": GAIN,
        "version": 1,
    }


def projections(engine):
    return {
        f"{i}.{letter}": getattr(layers_of(engine)[i].self_attn, letter + "_proj")
        for i in LAYERS
        for letter in "qv"
    }


def verified(role):
    file = path(role)
    data = read(file)
    if data["spec"] != spec(role) or data["sha256"] != checksum(
        file.with_suffix(".safetensors")
    ):
        raise ValueError("Unverified teacher edit")
    return data


def train(role):
    import torch
    from safetensors.torch import save_file

    dest = path(role)
    if dest.is_file():
        return verified(role)
    meta = spec(role)
    engine, fp = load_checked(SOURCES[role])
    if fp != meta["source"]["digest"]:
        raise ValueError("Wrong student")
    engine.model.requires_grad_(False)
    rows = route_shift.training(
        engine.tok,
        depth.supervision()["mapped"],
        "permuted",
        meta["rewrite"],
        SETTINGS["epochs"],
    )
    if len(rows) != 864:
        raise ValueError("Wrong training budget")
    torch.manual_seed(SETTINGS["seed"])
    handles, weights, adapters = [], {}, []
    try:
        for name, module in projections(engine).items():
            adapter = low_rank(module, SETTINGS["rank"], gain=GAIN, handles=handles)
            weights[name + ".A"], weights[name + ".B"] = adapter[0]
            adapters.append(adapter)
        fit(
            engine,
            rows,
            SimpleNamespace(**SETTINGS),
            adapter_layers=[],
            extra_adapters=adapters,
        )
    finally:
        for h in handles:
            h.remove()
    if fingerprint(engine.model) != fp or not all(
        torch.isfinite(x).all() and x.norm() > 0 for x in weights.values()
    ):
        raise ValueError("Source changed or invalid factors")
    ROOT.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".partial")
    save_file({k: v.detach().cpu().contiguous() for k, v in weights.items()}, str(tmp))
    sha = checksum(tmp)
    tmp.replace(dest.with_suffix(".safetensors"))
    write(dest, {"spec": meta, "sha256": sha})
    return verified(role)


def job(role):
    from campaign import Work

    return Work(
        "selective-fit-" + role,
        path(role),
        ("./torch-run", "selective_fit.py", role),
        (
            width.MARKER,
            *(
                depth.path("teacher", depth.FIT, mode)
                for mode in ("direct", "deliberating")
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=SOURCES)
    train(parser.parse_args().role)
