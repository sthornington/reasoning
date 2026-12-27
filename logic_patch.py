"""Merge the same 120B-guided edit in full, protected or norm-matched form."""

import argparse
import math

import logic_fit as f
import logic_groups as g
import logic_locality as locality
import logic_map as m
from core_fit import backbone_of, layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from relay_study import panel as routes
from route_transfer import load_checked
from skills_probe import LAB, digest
from trace_width import questions
from transfer import encode
from width_study import read

VARIANTS = {**dict.fromkeys(f.FITS, "full"), "protected": "project", "shrink": "shrink"}


def fit(variant):
    return variant if VARIANTS[variant] == "full" else "paired"


def name(role, variant):
    if role not in m.MODELS or variant not in VARIANTS:
        raise ValueError("Unknown logic edit")
    return f"logic_{role}_{variant}"


def marker(role, variant):
    return LAB / name(role, variant) / "checked.json"


def prompts(offset=0):
    return [q.prompt for q in questions("fit")[offset::16]] + [
        q.prompt for q in routes("depth_fit")[offset::72]
    ]


def configuration(role, variant):
    update = f.verified(role, fit(variant))
    return {
        "spec": update["spec"],
        "update": update["sha256"],
        "mode": VARIANTS[variant],
        "anchors": digest((prompts(), prompts(1))),
        "variant": variant,
        "locality": g.identity(locality.SPLIT),
        "version": 2,
    }


def inputs(tok, offset, device):
    import torch

    xs = [
        encode(tok, {"system": g.DIRECT, "user": q, "gold": "A"})[0]
        for q in prompts(offset)
    ]
    size = max(map(len, xs))
    tokens = torch.tensor(
        [x + [tok.pad_token_id] * (size - len(x)) for x in xs], device=device
    )
    ends = torch.tensor([len(x) - 1 for x in xs], device=device)
    return tokens, ends


def predictions(engine, batch, modules=()):
    import torch

    tokens, ends = batch
    mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] <= ends[:, None]
    samples = []

    def capture(module, args):
        samples.append(args[0][mask].clone())

    hooks = []
    try:
        for layer in modules:
            hooks.append(layer.register_forward_pre_hook(capture))
        h = backbone_of(engine)(input_ids=tokens, use_cache=False).last_hidden_state
        logits = engine.model.lm_head(
            h[torch.arange(len(tokens), device=tokens.device), ends]
        ).float()
    finally:
        for hook in hooks:
            hook.remove()
    if len(samples) != len(modules):
        raise ValueError("Missing protected inputs")
    return logits, samples


def choose_delta(a, b, x, mode):
    import torch

    if mode not in VARIANTS.values():
        raise ValueError("Unknown projection")
    # QR includes an arbitrary orthogonal completion when input rows are dependent.
    # Remove exact repeats and test suppression directly on the entire collection.
    full = b @ a
    if mode == "full":
        return full, 1.0
    unique = torch.unique(x, dim=0)
    if len(unique) >= x.shape[1]:
        raise ValueError("No remaining input dimensions")
    q = torch.linalg.qr(unique.T, mode="reduced").Q
    projected = a - (a @ q) @ q.T
    if (x @ projected.T).norm() > 1.0e-4 * (x @ a.T).norm():
        raise ValueError("Projection did not remove anchor response")
    protected = b @ projected
    ratio = float(protected.norm() / full.norm())
    if not 0 < ratio < 1:
        raise ValueError("Uninformative projection")
    return (protected if mode == "project" else full * ratio), ratio


def replacements(modules, inds, factors, anchor, mode):

    edits = []
    stats = []
    for layer, i, x in zip(modules, inds, anchor, strict=True):
        w = layer.weight
        a, b = factors[f"{i}.A"], factors[f"{i}.B"]
        if a.shape != (f.SETTINGS["rank"], w.shape[1]) or b.shape != (
            w.shape[0],
            f.SETTINGS["rank"],
        ):
            raise ValueError("Wrong update shape")
        delta, ratio = choose_delta(a, b, x.float(), mode)
        new = (w.float() + f.SETTINGS["gain"] * delta).to(w.dtype)
        actual = new.float() - w.float()
        norm = float(actual.norm())
        if not 0 < norm < math.inf:
            raise ValueError("Invalid BF16 edit")
        orig = x.float() @ w.float().T
        spill = float((x.float() @ actual.T).norm() / orig.norm())
        edits.append(new)
        stats.append({"layer": i, "norm": norm, "ratio": ratio, "spill": spill})
    return edits, stats


def probe(engine, batches):
    return [predictions(engine, batch)[0] for batch in batches]


def signature(outputs):
    import hashlib

    h = hashlib.sha256()
    for x in outputs:
        h.update(x.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def patch(role, variant):
    import torch
    import torch.nn.functional as fn
    from safetensors.torch import load_file

    config = configuration(role, variant)
    dest = LAB / name(role, variant)
    if dest.exists():
        if read(dest / "change.json")["config"] != config:
            raise ValueError("Changed existing edit")
        return
    tmp = dest.with_suffix(".partial")
    tmp.mkdir(exist_ok=True)
    factors = load_file(
        str(f.path(role, fit(variant)).with_suffix(".safetensors")), device="cuda:0"
    )
    engine, fp = load_checked(m.MODELS[role])
    if fp != config["spec"]["source"]:
        raise ValueError("Changed source")
    # Capture hooks execute in layer order, independent of selection ranking.
    inds = sorted(config["spec"]["indices"])
    modules = [layers_of(engine)[i].self_attn.o_proj for i in inds]
    weights = [layer.weight for layer in modules]
    batches = [inputs(engine.tok, i, "cuda") for i in (0, 1)]
    hooks = []

    def substitute(new):
        def change(module, args, output):
            return fn.linear(args[0], new)

        return change

    with torch.no_grad():
        before = probe(engine, batches)
        _, anchor = predictions(engine, batches[0], modules)
        edits, stats = replacements(modules, inds, factors, anchor, config["mode"])
        survey = locality.survey(engine, modules, edits)
        try:
            for module, new in zip(modules, edits, strict=True):
                hooks.append(module.register_forward_hook(substitute(new)))
            expected = signature(probe(engine, batches))
        finally:
            for h in hooks:
                h.remove()
        try:
            for layer, new in zip(modules, edits, strict=True):
                layer.weight = torch.nn.Parameter(new, requires_grad=False)
            after = probe(engine, batches)
            if (
                signature(after) != expected
                or locality.observe(engine) != survey["after"]
            ):
                raise ValueError("Weight and activation interventions differ")
            differences = [
                float((x.softmax(-1) - y.softmax(-1)).abs().sum(-1).mean() / 2)
                for x, y in zip(before, after, strict=True)
            ]
            store(engine, tmp)
            write(
                tmp / "change.json",
                {
                    "config": config,
                    "stats": stats,
                    "distance": differences,
                    "replay": expected,
                    "locality": survey,
                },
            )
        finally:
            for layer, old in zip(modules, weights, strict=True):
                layer.weight = old
        if (
            locality.observe(engine) != survey["before"]
            or fingerprint(engine.model) != fp
            or signature(probe(engine, batches)) != signature(before)
        ):
            raise ValueError("Rollback failed")
    tmp.rename(dest)


def checked(role, variant):
    folder = marker(role, variant).parent
    meta = read(folder / "change.json")
    locality.check(meta["locality"])
    original = read(LAB / m.MODELS[role] / "export.json")
    info = read(folder / "export.json")
    if (
        meta["config"] != configuration(role, variant)
        or info["digest"] == original["digest"]
        or any(info[k] != original[k] for k in ("bytes", "parameters"))
        or [r["layer"] for r in meta["stats"]]
        != sorted(meta["config"]["spec"]["indices"])
        or len(meta["distance"]) != 2
        or any(not 0 <= v <= 1 for v in meta["distance"])
    ):
        raise ValueError("Incorrect logic patch")
    return {"model": info["digest"], "metadata": digest(meta)}


def verify(role, variant):
    import torch

    key = name(role, variant)
    info = checked(role, variant)
    engine, fp = load_checked(key)
    with torch.inference_mode():
        answers = probe(engine, [inputs(engine.tok, i, "cuda") for i in (0, 1)])
        if (
            locality.observe(engine)
            != read(LAB / key / "change.json")["locality"]["after"]
        ):
            raise ValueError("Changed logic responses after reload")
    if (
        fp != info["model"]
        or signature(answers) != read(LAB / key / "change.json")["replay"]
    ):
        raise ValueError("Reload mismatch")
    write(marker(role, variant), info)


def jobs(role, variant):
    from campaign import Work

    folder = marker(role, variant).parent
    for action in ("patch", "verify"):
        build = action == "patch"
        yield Work(
            f"logic-{action}-{role}-{variant}",
            folder / "change.json" if build else marker(role, variant),
            ("./torch-run", "logic_patch.py", role, variant, action),
            (f.path(role, fit(variant)) if build else folder / "change.json",),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=m.MODELS)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("action", choices=["patch", "verify"])
    args = parser.parse_args()
    (patch if args.action == "patch" else verify)(args.role, args.variant)
