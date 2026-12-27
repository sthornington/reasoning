"""Fit a fixed set of donor lessons directly in the compressed file."""

import math

import card_practice as practice
import next_lookup as x
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

n, base = x.n, x.base


def settings():
    with x.b.o.t.source_snapshot():
        cfg = x.config()
        donor = x.f.info(x.DONOR)
        training = practice.settings()
    if any(donor[k] != v for k, v in training.items()):
        raise ValueError("Different donor training")
    return {
        **cfg,
        "lessons": donor["lessons"],
        "training": donor["training"],
        "schedule": donor["schedule"],
        "selection": read(x.DONE)["digest"],
    }


def sites(plan, key):
    if key not in x.FITS:
        raise ValueError("Unknown training sites")
    return plan["sites"][key.removeprefix("lookup-fit-")]


def run():
    import torch

    cfg = settings()
    plan = x.checked()
    rows = [row for group in practice.curriculum() for row in group]
    with x.f.deployed() as (engine, g), x.reduced(engine, g, cfg) as (modules, _):
        panels = x.batches(engine.tok)
        guards = base.batches(engine.tok)
        items = [n.transfer.encode(engine.tok, row) for row in rows]
        fp = fingerprint(engine.model)

        def measure():
            return {k: base.s.last(engine, v) for k, v in panels.items()}

        def verify(a, z):
            if any(not torch.equal(a[k], z[k]) for k in x.PANELS):
                raise ValueError("Scale intervention mismatch")

        with torch.no_grad():
            before = measure()
            if {k: x.scores(v) for k, v in before.items()} != plan["base"]:
                raise ValueError("Changed compressed baseline")
        result = {}
        for key in x.FITS:
            chosen = {k: modules[k] for k in sites(plan, key)}
            torch.manual_seed(practice.SETTINGS["seed"])
            print("Fitting", key, len(chosen), flush=True)
            weights, losses = practice.fit(engine, chosen, items)
            with torch.no_grad():
                verify(before, measure())
                with n.apply(modules, weights, activations=True):
                    active = measure()
                verify(before, measure())
                decoded, meta = n.export(
                    g,
                    cfg,
                    key,
                    modules,
                    weights,
                    source=x.d.path(x.SOURCE),
                    destination=x.path(key),
                )
                with n.apply(modules, decoded):
                    deployed = measure()
                    verify(active, deployed)
                    guard = base.measurements(base.logits(engine, guards), guards)
                verify(before, measure())
                if fingerprint(engine.model) != fp:
                    raise ValueError("Scale fit changed baseline")
                result[key] = {
                    "scores": {k: x.scores(v) for k, v in deployed.items()},
                    "guards": guard,
                    "meta": meta,
                    "losses": losses,
                }
                print(
                    "Restored",
                    key,
                    [s["correct"] for s in result[key]["scores"].values()],
                    flush=True,
                )
    write(x.TRAINED, {"spec": cfg, "data": result, "digest": digest(result)})


def checked(key=None):
    rec = read(x.TRAINED)
    with x.b.o.t.source_snapshot():
        cfg = settings()
        plan = x.checked()
    data = rec["data"]
    if rec["spec"] != cfg or digest(data) != rec["digest"] or set(data) != set(x.FITS):
        raise ValueError("Changed fitting comparison")
    for k, arm in data.items():
        meta = arm["meta"]
        if (
            meta != read(x.path(k).with_suffix(".json"))
            or any(meta[name] != value for name, value in cfg.items())
            or meta["format"] != k
            or meta["vectors"] != len(sites(plan, k))
            or not 0 < meta["changed"] <= x.b.f.HIDDEN * meta["vectors"]
            or x.path(k).stat().st_size != cfg["bytes"]
            or set(arm["scores"]) != set(x.PANELS)
            or len(arm["losses"]) != practice.SETTINGS["updates"]
            or any(
                len(v) != 3 or not all(math.isfinite(z) and z >= 0 for z in v)
                for v in arm["losses"]
            )
        ):
            raise ValueError("Unverified fitted weights")
    return data if key is None else data[key]["meta"]


def job():
    from campaign import Work

    return Work(
        "second-lookup-fit", x.TRAINED, ("./torch-run", "lookup_train.py"), (x.DONE,)
    )


if __name__ == "__main__":
    if not x.TRAINED.exists():
        run()
    checked()
