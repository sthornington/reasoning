"""Compare rank-matched and site controls for the learned evidence-order exchange."""

import argparse
import math

import order_reflect as o
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

f, d = o.f, o.d


def arms(kind):
    return [k for k in f.CONTROLS if f.family(k) == kind]


def marker(kind):
    return o.marker(kind).with_name("controls.json")


def config(kind):
    cfg = o.config(kind)
    pad, full, *_ = o.arms(kind)
    original = o.checked(kind)["edits"]
    random = f.checked(kind)["sites"]["random"]
    if set(random) & set(cfg["sites"]):
        raise ValueError("Random controls must be disjoint in this comparison")
    return {
        **cfg,
        "random": random,
        "source": {k: original[k]["sha256"] for k in (pad, full)},
        "sizes": [
            original[pad]["bytes"],
            (f.l.path(f.r.LIFT) if kind == "intact" else f.p.path(f.r.CUT))
            .stat()
            .st_size,
        ],
        "shift": 1,
    }


def shorten(a, b, rank=d.RANK):
    """Best fixed-rank approximation to B @ A, without forming the full product."""
    import torch

    if a.shape[0] != b.shape[1] or not 0 < rank <= a.shape[0]:
        raise ValueError("Wrong factor ranks")
    qa, ra = torch.linalg.qr(a.cpu().double().T, mode="reduced")
    qb, rb = torch.linalg.qr(b.cpu().double(), mode="reduced")
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    left = s[:rank].sqrt()[:, None] * (vh[:rank] @ qa.T)
    right = (qb @ u[:, :rank]) * s[:rank].sqrt()
    residual = float(s[rank:].norm() / s.norm())
    return (left.to(a), right.to(b)), residual


def modify(parent, full, sites, shift):
    small, baseline, scrambled = list(parent), list(parent), list(full)
    residual = {}
    for i, (a, b) in enumerate(full):
        x, y = parent[i]
        if not (x.equal(a[: d.RANK]) and y.equal(b[:, : d.RANK])):
            raise ValueError("Base factors changed")
        if i not in sites:
            if a[d.RANK :].any() or b[:, d.RANK :].any():
                raise ValueError("Unexpected target")
            continue
        small[i], residual[str(i)] = shorten(a, b)
        baseline[i], _ = shorten(x, y)
        z = b.clone()
        z[:, d.RANK :] = b[:, d.RANK :].roll(shift, 1)
        scrambled[i] = (a, z)
    return scrambled, small, baseline, residual


def experiment(engine, g, cfg):
    import torch

    kind = cfg["kind"]
    random, scramble, short, baseline = arms(kind)
    layers = o.s.n.base.core.layers_of(engine)
    params, full = [
        f.r.b.load_adapter(g, f.path(k), cfg["source"][k], cfg["width"], rank=o.RANK)
        for k in o.arms(kind)[:2]
    ]
    parent = [
        (a[: d.RANK].contiguous(), b[:, : d.RANK].contiguous()) for a, b in params
    ]
    shifted, reduced, original, loss = modify(parent, full, cfg["sites"], cfg["shift"])
    batch = f.h.c.batch(engine.tok, f.panel("training"))

    def measure():
        return o.s.n.base.s.last(engine, batch)

    start = measure()
    captured = {}
    with (
        d.install(engine, parent),
        o.positions(layers, batch[1], cfg["random"], capture=captured),
        f.h.exchange(engine, cfg["random"], batch[1]),
    ):
        measure()
    extra = {
        i: o.fit_pair(x, layers[i].mlp.down_proj.weight, parent[i])[0]
        for i, x in captured.items()
    }
    if not start.equal(measure()):
        raise ValueError("Swap failed to roll back")
    edits = {}
    for key, values in [
        (random, o.expand(parent, extra, 1.0)),
        (scramble, shifted),
        (short, reduced),
        (baseline, original),
    ]:
        rank = values[0][0].shape[0]
        with d.install(engine, values):
            logits = measure()
        path = f.path(key)
        fresh = d.export(g, path, values, alpha=o.SCALE * rank)
        with d.install(engine, fresh):
            if not torch.equal(logits, measure()):
                raise ValueError("Failed weight replay")
        if not start.equal(measure()):
            raise ValueError("Failed weight rollback")
        edits[key] = {
            "sha256": checksum(path),
            "bytes": path.stat().st_size,
            "rank": rank,
        }
        print(key, rank, edits[key]["bytes"], flush=True)
    return {"edits": edits, "lost": loss}


def validate(cfg, data):
    edits = data["edits"]
    if (
        set(edits) != set(arms(cfg["kind"]))
        or len({v["sha256"] for v in edits.values()} | set(cfg["source"].values())) != 6
    ):
        raise ValueError("Missing or duplicate edits")
    if set(data["lost"]) != set(map(str, cfg["sites"])) or not all(
        math.isfinite(x) and 0 <= x < 1 for x in data["lost"].values()
    ):
        raise ValueError("Invalid error")
    for i, k in enumerate(arms(cfg["kind"])):
        got = edits[k]
        if (
            got["rank"] != (o.RANK if i < 2 else d.RANK)
            or got["bytes"] != cfg["sizes"][i // 2]
            or f.path(k).stat().st_size != got["bytes"]
            or checksum(f.path(k)) != got["sha256"]
        ):
            raise ValueError("Invalid size or changed file")


def run(kind):
    import torch

    cfg = config(kind)
    with o.s.card_focus.deployed(f.MODELS[kind]) as (engine, g), torch.no_grad():
        if checksum(f.model(arms(kind)[0])) != cfg["base"]:
            raise ValueError("Changed checkpoint")
        data = experiment(engine, g, cfg)
    validate(cfg, data)
    if cfg != config(kind):
        raise ValueError("Conditions changed")
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale controls")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job(kind):
    from campaign import Work

    return Work(
        "order-control-" + kind,
        marker(kind),
        ("./torch-run", "order_control.py", kind),
        (o.marker(kind),),
    )


def report():
    lines = []
    for kind in f.MODELS:
        if not marker(kind).exists():
            continue
        data = checked(kind)
        cfg = config(kind)
        size = f.model(arms(kind)[0]).stat().st_size
        for index, k in enumerate(arms(kind)):
            record = data["edits"][k]
            sites = cfg["random" if index == 0 else "sites"]
            lines.append(
                row(
                    f.FILES[k],
                    ", ".join(map(str, sites)),
                    record["rank"],
                    f"{size + record['bytes']:,}",
                    f"{max(data['lost'].values()):.2%}" if index == 2 else "–",
                )
            )
    if not lines:
        return []
    return [
        "### Can the fitted exchange fit back into eight components?",
        "",
        "The [controls](ACTIVATIONS.md#does-the-fit-require-the-selected-layers-and-extra-rank) change the selected layers, correspondence or available rank. Residual is the largest relative Frobenius error across the four updated layers from reducing the combined adapter to rank eight, before file rounding. It measures weight error. The catalog tables separately score decisions made by each exported file.",
        "",
        "| File | Layers | Rank | Total bytes | Residual |",
        "|---|---|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    run(parser.parse_args().kind)
