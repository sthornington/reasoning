"""Match measured BF16 update distances and test a direction shared by two training runs."""

import argparse
import math

from distill_answers import store
from evidence_policy import ROOT
from host_snapshot import fingerprint
from inquiry import write
from policy_train import student, trained
from route_transfer import load_checked, projections, transplant
from skills_probe import LAB
from width_study import SEEDS, read

OUT = ROOT / "geometry"
ARMS = ("short", "long", "middle")


def name(seed, arm):
    return f"policy_{seed}_geometry_{arm}"


def inner(a, b):
    import torch

    return (
        torch.stack([(x * y).sum() for x, y in zip(a, b, strict=True)])
        .double()
        .sum()
        .item()
    )


def geometry(a, b):
    x = math.sqrt(inner(a, a))
    y = math.sqrt(inner(b, b))
    if x * y == 0 or not math.isfinite(x * y):
        raise ValueError("Degenerate training change")
    return {"soft": x, "keys": y, "cosine": inner(a, b) / (x * y)}


def direction(a, b, arm):
    info = geometry(a, b)
    if arm == "short":
        return b, info["soft"]
    if arm == "long":
        return a, info["keys"]
    if arm == "middle":
        return [
            x / info["soft"] + y / info["keys"] for x, y in zip(a, b, strict=True)
        ], info["soft"]
    raise ValueError(arm)


def rounded(x, d, gain):
    return (x.float() + d * gain).to(x.dtype)


def match(original, delta, target):
    """Choose by actual distance only. No downstream scores are used."""
    import torch

    def actual(alpha):
        energy = []
        for x, d in zip(original, delta, strict=True):
            w = rounded(x, d, alpha)
            energy.append((w.float() - x.float()).square().sum())
        return math.sqrt(torch.stack(energy).double().sum().item())

    if not target > 0 or not math.isfinite(target):
        raise ValueError("Invalid radius")
    norm = math.sqrt(inner(delta, delta))
    if not norm > 0 or not math.isfinite(norm):
        raise ValueError("Zero or invalid direction")
    lo, hi = 0.0, 2 * target / norm
    trials = []
    for _ in range(6):
        found = actual(hi)
        trials.append((abs(found - target), hi, found))
        if found >= target:
            break
        hi *= 2
    else:
        raise ValueError("No upper bound")
    for _ in range(16):
        gain = (lo + hi) * 0.5
        found = actual(gain)
        trials.append((abs(found - target), gain, found))
        if found > target:
            hi = gain
        else:
            lo = gain
    error, gain, found = min(trials)
    return {
        "target": target,
        "gain": gain,
        "observed": found,
        "relative_error": error / target,
    }


def run(seed):
    import torch
    from torch import nn

    base, identity = load_checked(student(seed))
    soft, soft_id = load_checked(trained(seed, "soft"))
    keys, key_id = load_checked(trained(seed, "keys"))
    data = read(LAB / trained(seed, "soft") / "policy.json")
    if data["source"] != identity or {**data, "arm": "keys"} != read(
        LAB / trained(seed, "keys") / "policy.json"
    ):
        raise RuntimeError("Unmatched inputs")
    models = [base, soft, keys]
    modules = [projections(m) for m in models]
    metadata = {"student": identity, "soft": soft_id, "keys": key_id, "seed": seed}
    with torch.no_grad():
        for other in modules[1:]:
            with transplant(other, modules[0], range(26)):
                if (
                    fingerprint(soft.model if other is modules[1] else keys.model)
                    != identity
                ):
                    raise RuntimeError("Differences outside projections")
        flat = [[p for pair in group for p in pair] for group in modules]
        original = [p.weight for p in flat[0]]
        a, b = (
            [p.weight.float() - x.float() for p, x in zip(group, original, strict=True)]
            for group in flat[1:]
        )
        observation = geometry(a, b)
        print("Original updates", observation, flush=True)
        info = {}
        for arm in ARMS:
            target_dir = LAB / name(seed, arm)
            if (target_dir / "policy.json").exists():
                existing = read(target_dir / "policy.json")
                if existing["parents"] != metadata or existing["arm"] != arm:
                    raise RuntimeError("Inconsistent recovery")
                info[arm] = existing["distance"]
                continue
            delta, target = direction(a, b, arm)
            measure = match(original, delta, target)
            try:
                for module, x, d in zip(flat[0], original, delta, strict=True):
                    module.weight = nn.Parameter(
                        rounded(x, d, measure["gain"]), requires_grad=False
                    )
                step = [
                    p.weight.float() - x.float()
                    for p, x in zip(flat[0], original, strict=True)
                ]
                if not math.isclose(
                    math.sqrt(inner(step, step)), measure["observed"], rel_tol=1e-6
                ):
                    raise RuntimeError("Unexpected physical radius")
                for part, arr in (("soft", a), ("keys", b)):
                    measure[part] = inner(arr, step) / (
                        observation[part] * measure["observed"]
                    )
                del step
                print(arm, measure, flush=True)
                temp = target_dir.with_name(target_dir.name + ".partial")
                temp.mkdir(exist_ok=True)
                store(base, temp)
                write(temp / "width.json", read(LAB / student(seed) / "width.json"))
                write(
                    temp / "policy.json",
                    {**data, "parents": metadata, "distance": measure, "arm": arm},
                )
                temp.rename(target_dir)
                info[arm] = measure
            finally:
                for p, x in zip(flat[0], original, strict=True):
                    p.weight = x
            if fingerprint(base.model) != identity:
                raise RuntimeError("Rollback failed")
        for model, expected in zip(models, [identity, soft_id, key_id], strict=True):
            if fingerprint(model.model) != expected:
                raise RuntimeError("Changed parent")
        write(
            OUT / str(seed) / "geometry.json",
            {"parents": metadata, "original": observation, "edits": info},
        )


def jobs(seed):
    from campaign import Work

    complete = OUT / str(seed) / "geometry.json"
    yield Work(
        f"policy-geometry-{seed}",
        complete,
        ("./torch-run", "policy_geometry.py", str(seed)),
        tuple(ROOT / trained(seed, arm) / "complete.json" for arm in ("soft", "keys")),
    )
    for arm in ARMS:
        model = name(seed, arm)
        yield Work(
            "eval-" + model,
            ROOT / model / "complete.json",
            ("./torch-run", "policy_eval.py", model),
            (complete,),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
