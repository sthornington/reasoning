"""Separate the effect of preserving six full MLPs from shrinking their complement."""

import argparse
from contextlib import contextmanager

from core_fit import layers_of, ntext
from host_snapshot import fingerprint
from inquiry import write
from redistribute import layout, name
from route_transfer import load_checked
from subtraction import EVAL, ROOT, narrow, tasks
from width_eval import evaluate_exact
from width_study import SEEDS, SOURCE_WIDTH, read


def job(seed):
    from campaign import Work

    return Work(
        f"sub-swap-{seed}",
        ROOT / str(seed) / "swap/complete.json",
        ("./torch-run", "subtraction_swap.py", str(seed)),
        tuple(ROOT / m / "complete.json" for m in (narrow(seed), name(seed, "top"))),
    )


@contextmanager
def exchange(left, right, sites):
    pairs = [(left[i], right[i]) for i in sites]
    if len(set(sites)) != len(pairs):
        raise ValueError("Repeated site")
    saved = [(a.mlp, b.mlp) for a, b in pairs]
    try:
        for (a, b), (x, y) in zip(pairs, saved, strict=True):
            a.mlp, b.mlp = y, x
        yield
    finally:
        for (a, b), (x, y) in zip(pairs, saved, strict=True):
            a.mlp, b.mlp = x, y


def run(seed):
    folder = ROOT / str(seed) / "swap"
    folder.mkdir(parents=True, exist_ok=True)
    models = (narrow(seed), name(seed, "top"))
    left, right = map(load_checked, models)
    for model, (_, identifier) in zip(models, (left, right), strict=True):
        if identifier != read(ROOT / model / "complete.json")["identity"]:
            raise RuntimeError("Mismatched source")
    sizes = layout(seed, "top")
    sites = [i for i, size in enumerate(sizes) if size == SOURCE_WIDTH]
    if set(sites) != set(read(ROOT / "selection.json")["groups"]["top"]):
        raise RuntimeError("Wrong preserved blocks")
    a, b = left[0], right[0]
    budget = ntext(a)
    if ntext(b) != budget:
        raise RuntimeError("Unmatched starting point")
    meta = {"sources": [left[1], right[1]], "sites": sites, "budget": budget}
    protocol = folder / "protocol.json"
    if protocol.exists() and read(protocol) != meta:
        raise RuntimeError("Swap changed")
    write(protocol, meta)
    try:
        with exchange(layers_of(a), layers_of(b), sites):
            difference = (
                3 * len(sites) * (SOURCE_WIDTH - 5120) * a.model.config.hidden_size
            )
            if (ntext(a), ntext(b)) != (budget + difference, budget - difference):
                raise RuntimeError("Incorrect swap sizes")
            for condition, engine in (("restore", a), ("shrink", b)):
                meta[condition] = ntext(engine)
                for split in EVAL:
                    evaluate_exact(
                        engine, tasks(split), folder / f"{condition}-{split}.json"
                    )
    finally:
        for engine, identifier in (left, right):
            if fingerprint(engine.model) != identifier:
                raise RuntimeError("Failed to undo swap")
    write(folder / "complete.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", choices=SEEDS, type=int)
    run(p.parse_args().seed)
