"""Apply the identical verified teacher curriculum to three smaller exports."""

import math

import card_practice as practice
import projection_fold as p
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

x, base = p.x, p.base
DONE = p.ROOT / "refit.json"


def settings():
    return {
        **p.budget(x.checked(p.SOURCE)),
        "version": 1,
        "files": read(p.DONE)["digest"],
        "lessons": digest(practice.curriculum()),
        "schedule": digest(list(practice.schedule())),
        "training": practice.SETTINGS,
    }


def run():
    import torch

    result = {}
    refs = p.checked()
    cfg = settings()
    with p.f.deployed() as (engine, g, panels, raw):
        original = base.core.remember(engine)
        modules = x.n.sites(engine)
        rows = [q for part in practice.curriculum() for q in part]
        inputs = [x.n.transfer.encode(engine.tok, q) for q in rows]
        for key, source in p.FITS.items():
            parent = refs[source]
            info = {**cfg, "parent": parent["sha256"]}
            src = base.decode(g, p.path(source), info["parent"])
            compact = [
                tuple(base.tensors.decode(src[k], "cuda") for k in x.b.f.o.names(i))
                for i in range(p.f.N)
            ]
            try:
                base.core.restore(engine, compact)
                fp = fingerprint(engine.model)
                before = base.logits(engine, panels)
                if base.measurements(before, panels) != parent["encoded"]:
                    raise ValueError("Parent mismatch")
                torch.manual_seed(practice.SETTINGS["seed"])
                with torch.enable_grad():
                    weights, losses = practice.fit(engine, modules, inputs)
                base.check_equal(before, base.logits(engine, panels))
                with x.n.apply(modules, weights, activations=True):
                    active = base.logits(engine, panels)
                base.check_equal(before, base.logits(engine, panels))
                decoded, meta = x.n.export(
                    g,
                    info,
                    key,
                    modules,
                    weights,
                    source=p.path(source),
                    destination=p.path(key),
                )
                with x.n.apply(modules, decoded):
                    edited = base.logits(engine, panels)
                    base.check_equal(active, edited)
                    stats = base.measurements(edited, panels)
                base.check_equal(before, base.logits(engine, panels))
                if fingerprint(engine.model) != fp:
                    raise ValueError("Rollback failure")
                result[key] = {"meta": meta, "scores": stats, "losses": losses}
                print("Verified refit", key, stats, flush=True)
            finally:
                base.core.restore(engine, original)
            base.check_equal(raw, base.logits(engine, panels))
    write(DONE, {"spec": cfg, "data": result, "digest": digest(result)})
    checked()


def checked(key=None):
    rec = read(DONE)
    data, cfg = rec["data"], settings()
    if rec["spec"] != cfg or digest(data) != rec["digest"] or set(data) != set(p.FITS):
        raise ValueError("Changed scale refit")
    sources = p.checked()
    for k, parent in p.FITS.items():
        meta = data[k]["meta"]
        if (
            read(p.path(k).with_suffix(".json")) != meta
            or any(meta[name] != v for name, v in cfg.items())
            or meta["parent"] != sources[parent]["sha256"]
            or meta["format"] != k
            or meta["vectors"] != 52
            or not 0 < meta["changed"] <= 52 * p.d.b.f.HIDDEN
            or p.path(k).stat().st_size != cfg["bytes"]
            or len(data[k]["losses"]) != practice.SETTINGS["updates"]
            or any(
                len(values) != 3 or not all(0 <= v < math.inf for v in values)
                for values in data[k]["losses"]
            )
        ):
            raise ValueError("Unverified refit")
    return data if key is None else data[key]["meta"]


def jobs():
    from campaign import Work

    yield Work(
        "projection-refit",
        DONE,
        ("./torch-run", "projection_fit.py"),
        (p.DONE, *(p.marker(k) for k in p.FITS.values())),
    )
    yield from p.trials(p.FITS, DONE)


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
