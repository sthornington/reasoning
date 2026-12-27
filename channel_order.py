"""Reorder a dense residual stream consistently before block quantization."""

import math
import random
from contextlib import contextmanager

import interchange as task
import interchange_fit as fit
from core_fit import layers_of
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import read

SOURCE = fit.name("mass")
BASE = task.BASE / "order"
MAP = BASE / "checked.json"
HIDDEN = 3072
SIZE = 256
LAYERS = 26
SEED = 705212
ARMS = {
    "contrast": "Digit interaction",
    "random": "Random channels",
    "energy": "Activation energy",
    "blocks": "Intact blocks",
}
SELECTION = ("contrast", "quiet", "random", "energy")


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown permutation")
    return "stream_order_" + arm


def plan():
    info = read(fit.record("mass"))
    fit.verify("mass", info)
    site = read(LAB / SOURCE / "treatment.json")["plan"]["site"]
    return {
        "source": info["model"],
        "sites": list(range(site - 2, site + 1)),
        "panels": task.spec("small")["panels"],
        "seed": SEED,
        "hidden": HIDDEN,
        "block": SIZE,
        "version": 1,
    }


def rank(energy, contrast, block=SIZE, seed=SEED):
    n = len(energy)
    if (
        n != len(contrast)
        or not n
        or block <= 0
        or n % block
        or any(
            not math.isfinite(x) or x < 0
            for series in (energy, contrast)
            for x in series
        )
    ):
        raise ValueError("Invalid coordinate scores")
    rng = random.Random(seed)
    return {
        "contrast": sorted(range(n), key=contrast.__getitem__, reverse=True),
        "energy": sorted(range(n), key=energy.__getitem__, reverse=True),
        "random": rng.sample(range(n), n),
        "blocks": [
            i * block + offset
            for i in rng.sample(range(n // block), n // block)
            for offset in range(block)
        ],
    }


def moments(x):
    """Last prompt position for related and unrelated digit changes."""
    if x.ndim != 2 or len(x) % 4:
        raise ValueError("Incomplete contrast")
    a, b, c, d = x.float().unflatten(0, (-1, 4)).unbind(1)
    return x.float().square().mean(0), ((b - a) - (d - c)).square().mean(0)


def collect(engine):
    import torch

    values = []
    families = task.groups("map")
    for j in range(0, len(families), 6):
        batch = task.batch(engine.tok, families[j : j + 6])
        idx = torch.arange(len(batch[0]), device=batch[0].device)
        hooks = []

        def record(m, args, out, idx=idx, batch=batch):
            values.append(moments(out[idx, batch[1]]))

        try:
            for layer in layers_of(engine):
                for module in (layer.input_layernorm, layer.post_attention_layernorm):
                    hooks.append(module.register_forward_hook(record))
            task.margins(engine, batch)
        finally:
            for h in hooks:
                h.remove()
    if len(values) != LAYERS * 2 * len(families) // 6:
        raise ValueError("Skipped a norm")

    def summarize(data):
        # Give every layer and sublayer equal weight.
        x = torch.stack(data).reshape(-1, 2 * LAYERS, HIDDEN).mean(0)
        return (x / x.mean(1, keepdim=True).clamp_min(1e-20)).mean(0).tolist()

    return {
        key: summarize(data)
        for key, data in zip(
            ("energy", "contrast"), zip(*values, strict=True), strict=True
        )
    }


def exchange(out, last, which):
    import torch

    if len(out) % 4 or last.shape != (len(out),):
        raise ValueError("Split families")
    idx = torch.arange(len(out), device=out.device)
    result = out.clone()
    result[idx[:, None], last[:, None], which] = out[
        (idx ^ 1)[:, None], last[:, None], which
    ]
    return result


@contextmanager
def intervention(engine, sites, last, which):
    def patch(m, args, out):
        return exchange(out, last, which)

    hooks = []
    try:
        for i in sites:
            layer = layers_of(engine)[i]
            for m in (layer.input_layernorm, layer.post_attention_layernorm):
                hooks.append(m.register_forward_hook(patch))
        yield
    finally:
        for h in hooks:
            h.remove()


def replicate(engine, sites, orders):
    import torch

    groups = task.groups("repeat")
    values = {arm: [] for arm in SELECTION}
    for start in range(0, len(groups), 6):
        panel = groups[start : start + 6]
        batch = task.batch(engine.tok, panel)
        base = task.margins(engine, batch)
        for arm in SELECTION:
            order = orders["contrast"][-SIZE:] if arm == "quiet" else orders[arm][:SIZE]
            which = torch.tensor(order, device=base.device)
            with intervention(engine, sites, batch[1], which):
                out = task.margins(engine, batch)
            values[arm].extend(task.score(panel, base.tolist(), out.tolist()))
            if not torch.equal(base, task.margins(engine, batch)):
                raise ValueError("Intervention rollback failed")
    return values


def axes(model):
    """Only the residual axis changes. Tied logits use the same embedding."""
    body = model.model
    if model.lm_head.weight is not body.embed_tokens.weight:
        raise ValueError("Expected tied embedding")
    axes = [(body.embed_tokens.weight, 1), (body.norm.weight, 0)]
    for l in body.layers:
        a, m = l.self_attn, l.mlp
        axes.extend(
            (p.weight, 1)
            for p in (a.q_proj, a.k_proj, a.v_proj, m.up_proj, m.gate_proj)
        )
        axes.extend(
            (p.weight, 0)
            for p in (
                l.input_layernorm,
                l.post_attention_layernorm,
                a.o_proj,
                m.down_proj,
            )
        )
    ids = [id(w) for w, dim in axes]
    if len(set(ids)) != len(ids) or set(ids) != {id(w) for w in model.parameters()}:
        raise ValueError("Missing or reused parameter")
    return axes


def permute(model, order):
    import torch

    items = axes(model)
    width = items[0][0].shape[1]
    if sorted(order) != list(range(width)) or any(
        w.shape[d] != width for w, d in items
    ):
        raise ValueError("Invalid residual basis")
    idx = torch.tensor(order, device=items[0][0].device)
    with torch.no_grad():
        for w, d in items:
            w.copy_(w.index_select(d, idx))


def inverse(order):
    return sorted(range(len(order)), key=order.__getitem__)


def check(data):
    if data["spec"] != plan() or set(data["exports"]) != set(ARMS):
        raise ValueError("Unexpected order trial")
    if (
        set(data["scores"]) != {"energy", "contrast"}
        or len(data["scores"]["energy"]) != HIDDEN
    ):
        raise ValueError("Changed residual width")
    orders = rank(**data["scores"])
    if len({tuple(x) for x in orders.values()}) != len(ARMS):
        raise ValueError("Duplicate order")
    if set(data["effects"]) != set(SELECTION):
        raise ValueError("Missing intervention")
    for v in data["effects"].values():
        if len(v) != len(task.groups("repeat")) or any(
            len(x) != 3 or not all(map(math.isfinite, x)) for x in v
        ):
            raise ValueError("Bad intervention")
    source = read(LAB / SOURCE / "export.json")
    for k, f in data["exports"].items():
        meta = read(LAB / name(k) / "export.json")
        if (
            f["model"] != meta["digest"]
            or f["model"] == source["digest"]
            or f["order"] != digest(orders[k])
            or any(meta[key] != source[key] for key in ("bytes", "parameters"))
            or not 0 <= f["max_margin_drift"] < math.inf
        ):
            raise ValueError("Incorrect permuted model")
    return data


def run():
    import torch

    spec = plan()
    engine, fp = load_checked(SOURCE)
    if fp != spec["source"] or len(layers_of(engine)) != LAYERS:
        raise ValueError("Source changed")
    engine.model.requires_grad_(False)
    with torch.inference_mode():
        scores = collect(engine)
        orders = rank(**scores)
        print("Discovery complete", flush=True)
        effects = replicate(engine, spec["sites"], orders)
        batch = task.batch(engine.tok, task.groups("repeat")[:6])
        base = task.margins(engine, batch)
        exports = {}
        for k, order in orders.items():
            folder = LAB / name(k)
            tmp = folder.with_suffix(".partial")
            permute(engine.model, order)
            try:
                probe = task.margins(engine, batch)
                if not folder.exists():
                    tmp.mkdir(exist_ok=True)
                    store(engine, tmp)
                    tmp.rename(folder)
                if fingerprint(engine.model) != read(folder / "export.json")["digest"]:
                    raise ValueError("Changed permutation on replay")
            finally:
                permute(engine.model, inverse(order))
            if fingerprint(engine.model) != fp or not torch.equal(
                base, task.margins(engine, batch)
            ):
                raise ValueError("Weight rollback failed")
            child, identity = load_checked(name(k))
            if not torch.equal(probe, task.margins(child, batch)):
                raise ValueError("Reload drift")
            permute(child.model, inverse(order))
            if fingerprint(child.model) != fp:
                raise ValueError("Inverse did not reproduce original weights")
            del child
            drift = (probe - base).abs().max().item()
            exports[k] = {
                "order": digest(order),
                "model": identity,
                "max_margin_drift": drift,
            }
            print("Reversed and reloaded", k, "max margin drift", drift, flush=True)
    data = {"spec": spec, "scores": scores, "effects": effects, "exports": exports}
    write(MAP, check(data))


def job():
    from campaign import Work

    return Work(
        "stream-order-map",
        MAP,
        ("./torch-run", "channel_order.py"),
        (fit.record("mass"),),
    )


if __name__ == "__main__":
    run()
