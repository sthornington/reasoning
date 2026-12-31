"""Freeze the earlier diagonal selection and vary only the sixteen-group order."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_sixteen_pack as prior
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
iso = prior.j.d.previous.isolate
ROOT = prior.fit.ROOT / "order"
SOURCE, SHUFFLE = ARMS = ("active-source", "active-shuffle")
u = iso(prior.u)
u.ARMS = ARMS
u.SOURCE = SOURCE
u.SHUFFLE = SHUFFLE
fit = iso(prior.fit)
fit.u = u
fit.ROOT = ROOT
fit.READY = ROOT / "selected.json"
fit.HELD = ROOT / "held.json"
d = iso(prior)
d.u, d.fit = u, fit
d.ROOT = ROOT / "deploy"
d.ARMS, d.MATCH = ARMS, SOURCE
d.READY = d.ROOT / "weights.json"


@cache
def original():
    return prior.fit.checked(verify=True)


def selection(gram, k):
    import numpy as np

    order = np.argsort(-gram.diagonal(), kind="stable")[: u.KEEP].tolist()
    if order != original()[k]["arms"][u.DIAGONAL]["keep"]:
        raise ValueError("Selection changed on recomputation")
    keep = sorted(order)
    shuffled = np.random.default_rng(u.SEED + 1024 + k).permutation(keep).tolist()
    return {SOURCE: keep, SHUFFLE: shuffled}, 0


def config():
    return {
        **prior.fit.config(),
        "selector": checksum(SCRIPT),
        "fixed": read(prior.fit.READY)["digest"],
    }


def at(path, fn):
    def verified(file=None, *args, **kwargs):
        return fn(file or path, *args, **kwargs)

    return verified


u.masks = selection
fit.config = config
fit.checked = at(fit.READY, fit.checked)
fit.tested = at(fit.HELD, fit.tested)
d.checked = at(d.READY, d.checked)


def aligned():
    rows = fit.checked(verify=True)
    for old, new in zip(original(), rows, strict=True):
        ids = sorted(old["arms"][u.DIAGONAL]["keep"])
        if any(sorted(new["arms"][m]["keep"]) != ids for m in ARMS):
            raise ValueError("Changed selection in packing controls")


def prepare():
    from campaign import Work

    dep = (prior.fit.HELD, prior.READY)
    for key, operation, out, lock in (
        ("fit", "fit", fit.READY, "gram"),
        ("held", "held", fit.HELD, "gram"),
        ("export", "pack", d.READY, "export"),
    ):
        yield Work(
            "active-groups-" + key,
            out,
            (
                "flock",
                f".local/budget-{lock}.lock",
                "./run-block-cut",
                "--sixteen-order",
                operation,
            ),
            dep,
        )
        dep = (*dep, out)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "fit":
            fit.run(False)
            aligned()
        elif mode == "held":
            aligned()
            fit.run(True)
        elif mode == "pack":
            aligned()
            d.run()
        else:
            raise ValueError("Unknown operation")
