"""Read the final BF16 tensors on CPU and check every restored projection against both parents."""

import re
from contextlib import ExitStack

import route_restore as study


def site(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.([qv])_proj\.weight$", name)
    if match:
        return match[2] + match[1]
    return None


def compare(parents, children, choices):
    import torch

    original, fit = parents
    keys = set(original.keys())
    if set(children) != set(choices) or any(
        set(obj.keys()) != keys for obj in (fit, *children.values())
    ):
        raise ValueError("Inconsistent parameter inventory")
    observed = {}
    for key in sorted(keys):
        k = site(key)
        a, b = original.get_tensor(key), fit.get_tensor(key)
        if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
            raise ValueError("Wrong tensor type or shape")
        if k in study.SITES:
            delta = b.float() - a.float()
            norm = delta.norm().item()
            if k in observed or not 0 < norm < float("inf"):
                raise ValueError("Invalid route update")
            observed[k] = (a.numel(), int((a != b).sum()), norm)
        elif not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            raise ValueError("Unexpected change in parent tensors")
        for arm, obj in children.items():
            expected = a if k in choices[arm] else b
            actual = obj.get_tensor(key)
            if actual.dtype != a.dtype or not torch.equal(
                actual.view(torch.int16), expected.view(torch.int16)
            ):
                raise ValueError("Mismatched restoration")
    if set(observed) != set(study.SITES):
        raise ValueError("Projection omitted")
    return observed


def audit():
    from safetensors import safe_open

    frozen, rep = study.validate()
    with ExitStack() as stack:

        def load(name):
            file = study.LAB / name / "model/model.safetensors"
            return stack.enter_context(safe_open(file, framework="pt", device="cpu"))

        parents = [load(study.label(study.SEED, k)) for k in ("base", study.FIT)]
        children = {arm: load(study.name(arm)) for arm in study.ARMS}
        observed = compare(parents, children, frozen["arms"])
    for arm, sites in frozen["arms"].items():
        total, changed, norm = zip(*(observed[s] for s in sites), strict=True)
        print(
            study.ARMS[arm],
            sum(total),
            "entries,",
            sum(changed),
            "changed, L2",
            round(sum(x * x for x in norm) ** 0.5, 5),
        )
    return {
        "selection": rep["selection"],
        "exports": rep["exports"],
        "matrices": observed,
    }


if __name__ == "__main__":
    study.write(study.BASE / "audit.json", audit())
