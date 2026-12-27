"""Locate arithmetic differences between equal-size reductions, then transfer physical MLPs."""

import argparse

from conditional_width import SIZE
from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from subtraction import ROOT, choose, tasks
from subtraction_probe import batches, forward, restore_at
from subtraction_swap import exchange
from width_study import SEEDS, label, read

SCAN = ROOT / "conditional"
ARMS = ("top", "rest", "late", "random")
TITLES = {
    "top": "Selected six",
    "rest": "Other twenty",
    "late": "Final six",
    "random": "Random six",
}
MAP, VERIFY = "difference", "repeat"


def model(seed, arm):
    return f"mix_{seed}_{arm}"


def sources(seed):
    return [label(seed, SIZE, method) for method in ("energy", "conditional")]


def selection(values):
    ranked = choose(values)
    picked = ranked["top"]
    return {
        "top": picked,
        "rest": [i for i in range(26) if i not in picked],
        "late": list(range(20, 26)),
        "random": ranked["random"],
    }


def differences(before, after):
    d = after - before
    return (d[:, 0] - d[:, 1]).tolist()


def inspect(base, donor, seed):
    import torch

    left, right = layers_of(base), layers_of(donor)
    data = list(batches(base.tok, MAP))
    original = forward(base, data)
    effects = []
    for i in range(26):
        with restore_at(left, right, [i]):
            effects.append(differences(original, forward(base, data)))
    if not torch.equal(original, forward(base, data)):
        raise RuntimeError("Mapping altered original")
    proposed = selection([sum(x) / len(x) for x in effects])
    fixed = (
        proposed
        if seed == SEEDS[0]
        else read(SCAN / str(SEEDS[0]) / "complete.json")["selected"]
    )
    data = list(batches(base.tok, VERIFY))
    old, new = forward(base, data), forward(donor, data)
    groups = {}
    for arm, sites in fixed.items():
        with restore_at(left, right, sites):
            intervention = forward(base, data)
        with exchange(left, right, sites):
            actual = forward(base, data)
            removed = forward(donor, data)
        if not torch.equal(intervention, actual):
            raise RuntimeError(
                "Physical transfer disagrees with activation substitution"
            )
        if not torch.equal(forward(base, data), old) or not torch.equal(
            forward(donor, data), new
        ):
            raise RuntimeError("Joint intervention altered baseline")
        groups[arm] = {
            "insert": differences(old, actual),
            "remove": differences(removed, new),
        }
    return {
        "discovery": effects,
        "proposed": proposed,
        "selected": fixed,
        "groups": groups,
        "gap": differences(old, new),
    }


def run(seed):
    import torch

    parents = sources(seed)
    (base, a), (donor, b) = map(load_checked, parents)
    first, second = [read(LAB / p / "width.json") for p in parents]
    if (
        any(
            first[k] != second[k]
            for k in ("parent", "parameters", "damping", "seed", "width")
        )
        or first["width"] != SIZE
        or first["seed"] != seed
        or (first["method"], second["method"]) != ("energy", "conditional")
    ):
        raise ValueError("Mismatched reductions")
    meta = {
        "parents": [a, b],
        "map": digest(tasks(MAP)),
        "replicate": digest(tasks(VERIFY)),
        "seed": seed,
    }
    folder = SCAN / str(seed)
    left, right = layers_of(base), layers_of(donor)

    def unchanged():
        if fingerprint(base.model) != a or fingerprint(donor.model) != b:
            raise ValueError("Source rollback failed")

    with torch.no_grad():
        with exchange(left, right, list(range(26))):
            if fingerprint(base.model) != b or fingerprint(donor.model) != a:
                raise ValueError("Differences outside MLPs")
        unchanged()
        if not (folder / "scan.json").is_file():
            write(folder / "scan.json", {**meta, **inspect(base, donor, seed)})
        info = read(folder / "scan.json")
        if any(info[k] != v for k, v in meta.items()):
            raise ValueError("Probe identity changed")
        unchanged()
        outputs = {}
        for arm, sites in info["selected"].items():
            target = LAB / model(seed, arm)
            recipe = {**meta, "sites": sites, "arm": arm}
            with exchange(left, right, sites):
                if not (target / "mix.json").is_file():
                    tmp = target.with_name(target.name + ".partial")
                    tmp.mkdir(exist_ok=True)
                    store(base, tmp)
                    write(tmp / "mix.json", recipe)
                    tmp.rename(target)
                record = read(target / "export.json")
                if (
                    read(target / "mix.json") != recipe
                    or record["parameters"] != first["parameters"]
                    or record["digest"] != fingerprint(base.model)
                ):
                    raise RuntimeError("Mismatched exported mix")
                outputs[arm] = record["digest"]
            unchanged()
        write(folder / "complete.json", {**info, "outputs": outputs})


def jobs(seed):
    from campaign import Work

    conditions = tuple(ROOT / source / "complete.json" for source in sources(seed))
    if seed != SEEDS[0]:
        conditions += (SCAN / str(SEEDS[0]) / "complete.json",)
    done = SCAN / str(seed) / "complete.json"
    yield Work(
        f"mix-probe-{seed}",
        done,
        ("./torch-run", "conditional_swap.py", str(seed)),
        conditions,
    )
    for arm in ARMS:
        name = model(seed, arm)
        yield Work(
            "evaluate-" + name,
            ROOT / name / "complete.json",
            ("./torch-run", "subtraction_eval.py", name),
            (done,),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
