"""Measure the original diagnostic again on independently loaded, permanent edits."""

import argparse
import gc
from math import isclose

from host_snapshot import fingerprint
from inquiry import write
from redistribute import GROUPS, LARGER, name
from route_transfer import load_checked
from skills_probe import digest
from subtraction import ROOT, names, narrow, tasks
from subtraction_probe import batches, forward, movement
from width_study import SEEDS, parent, read


def candidates(seed):
    return (*names(seed), *(name(seed, group) for group in GROUPS + LARGER))


def matches(a, b):
    # CUDA and CPU reductions may round differently.
    return a.keys() == b.keys() and all(
        isclose(v, b[k], abs_tol=1e-5) for k, v in a.items()
    )


def job(seed):
    from campaign import Work

    return Work(
        f"sub-recheck-{seed}",
        ROOT / str(seed) / "permanent.json",
        ("./torch-run", "subtraction_check.py", str(seed)),
        tuple(ROOT / model / "complete.json" for model in candidates(seed)),
    )


def response(model):
    import torch

    engine, identity = load_checked(model)
    if identity != read(ROOT / model / "complete.json")["identity"]:
        raise RuntimeError("Candidate changed after scoring")
    with torch.no_grad():
        result = forward(engine, list(batches(engine.tok, "replicate"))).cpu()
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Probe changed the weights")
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return result, identity


def run(seed):
    import torch

    dest = ROOT / str(seed)
    scan = read(dest / "scan.json")
    if scan["replicate"] != digest(tasks("replicate")):
        raise ValueError("Replication changed")
    base, original = response(narrow(seed))
    if scan["narrow"] != original or not matches(
        scan["effects"]["baseline"], movement(torch.zeros_like(base), base)
    ):
        raise RuntimeError("Failed to reproduce narrowed baseline")
    records = {}
    for model in candidates(seed):
        current, identity = (
            (base, original) if model == narrow(seed) else response(model)
        )
        effect = movement(base, current)
        if model == parent(seed) and (
            scan["parent"] != identity or not matches(scan["effects"]["gap"], effect)
        ):
            raise RuntimeError("Failed to reproduce original gap")
        differences = current - base
        records[model] = {
            "identity": identity,
            "effect": effect,
            "positive": int((differences[:, 0] > differences[:, 1]).sum()),
        }
        print(model, effect, flush=True)
    write(dest / "permanent.json", {"replicate": scan["replicate"], "rows": records})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=SEEDS, type=int)
    run(parser.parse_args().seed)
