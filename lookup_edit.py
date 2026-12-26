"""Can one Theta edit route only specified facts to search? Reversible 8B assay."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

from core_calibration import ROOT, packed
from core_fit import layers_of, loss
from follow_records import answer_prefixes
from get_theta import SIZES
from infer import Student
from theta_assay import capital_set, measurement, projection_direction


def cases():
    train = [s.split("|") for s in capital_set(True).splitlines()]
    random.Random(659).shuffle(train)
    fresh = [s.split("|") for s in capital_set(False).splitlines()]
    instruction = "If you need the atlas, write SEARCH followed by the country. Otherwise give just the city.\n"
    data = []
    fit = []
    for group, pairs in [
        ("target", train[:12]),
        ("contrast", train[12:]),
        ("fresh", fresh),
    ]:
        for country, city in pairs:
            action = "SEARCH " + country
            query = f"What is the capital city of {country}?\nAnswer:"
            if group != "fresh":
                target, foil = (action, city) if group == "target" else (city, action)
                fit.append(
                    (
                        group,
                        country,
                        instruction + f"Capital of {country}?\nAnswer:",
                        target,
                        foil,
                    )
                )
            for label, prompt, expected, other in [
                ("lookup", instruction + query, action, city),
                ("city", instruction + query, city, action),
                ("plain", f"The capital city of {country} is", city, action),
                (
                    "record",
                    instruction + f"Atlas: {country} has capital {city}.\n" + query,
                    city,
                    action,
                ),
                (
                    "key",
                    f"To look up the capital of {country}, use this country name as the search key:",
                    country,
                    city,
                ),
            ]:
                data.append((group + "/" + label, country, prompt, expected, other))
    return fit, data


def main():
    import torch

    sys.path.extend([".local/theta-src/src", ".local/theta-deps"])
    from theta import WeightSpacePipeline

    torch.manual_seed(912)
    torch.set_num_threads(5)
    engine = Student(role="middle", kernels=False, direct=True)
    engine.model.requires_grad_(False)
    weight = layers_of(engine)[12].mlp.up_proj.weight
    train, data = cases()
    objective, assess_train = measurement(engine, train)
    _, assess_eval = measurement(engine, [r for r in data if r[0].endswith("/lookup")])
    full = answer_prefixes(engine, data)
    blocks = packed(engine.tok, "dev", 8).to("cuda")
    weight.requires_grad_(True)
    grad = torch.autograd.grad(objective(), weight)[0].float()
    weight.requires_grad_(False)
    ids = grad.reshape(112, -1).norm(dim=1).topk(8).indices.sort().values
    rows = (ids[:, None] * 128 + torch.arange(128, device="cuda")).flatten()
    initial = weight[rows].float()
    gradient = grad[rows]
    del grad
    pipe = WeightSpacePipeline.from_pretrained(
        Path("/models/theta-1B") / SIZES["1B"], disable_mmap=True
    )
    pipe.model.eval().requires_grad_(False).to("cuda")
    _, step, noise, _ = projection_direction(
        pipe,
        weight,
        "language_model.model.layers.12.mlp.up_proj.weight",
        ids.tolist(),
        gradient,
    )
    del pipe
    out = ROOT / "lookup"
    out.mkdir(parents=True, exist_ok=True)
    print("selected", ids.tolist(), flush=True)

    @torch.no_grad()
    def check(label, direction=None, strength=0):
        new = initial
        if direction is not None:
            new = initial + direction * (strength * initial.norm() / direction.norm())
        weight.index_copy_(0, rows, new.to(weight.dtype))
        first = assess_eval()
        fitted = assess_train()
        complete = full(None, 1)
        success = Counter(row[0] for row, ok in zip(data, complete, strict=True) if ok)
        nll = sum(loss(engine, blocks)) / len(blocks)
        magnitude = float((weight[rows].float() - initial).norm() / initial.norm())
        result = {
            "full": complete,
            "success": success,
            "fit": fitted,
            "eval": first,
            "nll": nll,
            "windows": ids.tolist(),
            "relative_norm": magnitude,
        }
        (out / (label + ".json")).write_text(json.dumps(result, indent=2))
        print(
            label,
            round(nll, 4),
            "first",
            [x["top"] for x in first["summary"].values()],
            "full",
            dict(success),
            flush=True,
        )
        return result

    parent = check("parent")
    try:
        for strength in (0.02, 0.08):
            for name, vec in [
                ("theta", step),
                ("direct", -gradient),
                ("random", noise),
            ]:
                check(f"{name}-{strength}", vec, strength)
    finally:
        with torch.no_grad():
            weight.index_copy_(0, rows, initial.to(weight.dtype))
    assert parent == check("restored")
    print("Restoration verified", flush=True)


if __name__ == "__main__":
    main()
