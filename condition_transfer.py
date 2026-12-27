"""Transfer a lookup edit between two differently narrowed descendants, without training."""

from binding import source as lookup_source
from binding_portable import native_identity
from binding_probe import HEADS, SPAN
from dispatch_fit import columns
from dispatch_fit import recipe as original
from dispatch_probe import by_layer, changes
from dispatch_study import trained
from skills_probe import LAB
from width_study import read

# Cross donor selection and recipient gain without changing the training data.
GRAFTS = {
    "graft": ("Lookup transplant", "keys", False),
    "placebo": ("Random transplant", "keyrandom", False),
    "combined": ("Lookup and gain", "keys", True),
    "combinedrandom": ("Random and gain", "keyrandom", True),
}


def transfer_spec(seed, arm, scan):
    _, kind, scale = GRAFTS[arm]
    name = trained(seed, kind)
    donor = read(LAB / name / "dispatch.json")
    if (
        donor != original(seed, kind)
        or donor["source"] != read(LAB / lookup_source(seed) / "export.json")["digest"]
    ):
        raise ValueError("Invalid lookup donor")
    by_layer(donor["sites"])
    return {
        "donor": name,
        "digest": read(LAB / name / "export.json")["digest"],
        "ancestor": donor["source"],
        "sites": donor["sites"],
        "gain": scan["sites"]["selected"] if scale else [],
    }


def compose(base, donor, heads, factor, span=SPAN):
    import torch

    if (
        base.shape != donor.shape
        or base.dtype != donor.dtype
        or factor.ndim != 1
        or base.shape[1] != len(factor) * span
    ):
        raise ValueError("Incompatible projections")
    allowed = torch.zeros(base.shape[1], dtype=torch.bool, device=base.device)
    if heads:
        allowed[columns(heads, span, base.device)] = True
    delta = donor.float() - base.float()
    active = delta.ne(0).any(0)
    if (active & ~allowed).any() or (heads and not active.any()):
        raise ValueError("Out-of-scope donor columns or missing edit")
    # Add the original training delta once. Preserve its scale where the
    # separately discovered head gains touch the same columns.
    w = (base.float() * factor.repeat_interleave(span) + delta).to(base.dtype)
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite merged weights")
    return w


def transplant(engine, modules, spec):
    import torch
    from safetensors import safe_open
    from torch import nn

    from core_fit import layers_of

    groups = by_layer(spec["sites"])
    base = LAB / lookup_source(spec["seed"]) / "model/model.safetensors"
    donor = LAB / spec["donor"] / "model/model.safetensors"
    if (
        native_identity(base) != spec["ancestor"]
        or native_identity(donor) != spec["digest"]
    ):
        raise ValueError("Changed donor file")
    factors = changes(spec["gain"], "cuda") if spec["gain"] else None
    with (
        torch.no_grad(),
        safe_open(base, framework="pt") as b,
        safe_open(donor, framework="pt") as d,
    ):
        for i, layer in enumerate(layers_of(engine)):
            w = layer.self_attn.o_proj.weight
            key = f"model.layers.{i}.self_attn.o_proj.weight"
            if not torch.equal(w, b.get_tensor(key).to(w.device)):
                raise ValueError("Recipient and donor lack a shared projection basis")
            u = d.get_tensor(key).to(w.device)
            if i not in modules:
                if not torch.equal(w, u):
                    raise ValueError("Unexpected changes at unrelated layer")
                continue
            factor = (
                factors[i, 0]
                if factors is not None
                else torch.ones(HEADS, device=w.device)
            )
            new = compose(w, u, groups.get(i, []), factor)
            if factors is None and not torch.equal(new, u):
                raise ValueError("Failed lossless transplant")
            modules[i].weight = nn.Parameter(new, requires_grad=False)
