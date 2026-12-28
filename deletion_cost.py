"""Choose FFN channels by the loss after best replacement by the remaining channels."""

import argparse
import math
from contextlib import ExitStack

import projection_exchange as x
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, r = x.t, x.r
b = t.b
RULES = ("impact", "once", "refresh")


def key(n, rule):
    if rule not in RULES or n not in t.WIDTHS:
        raise ValueError("Unknown channel ranking")
    return f"track-{n}-{rule}"


def keys(n):
    return [key(n, rule) for rule in RULES]


def marker(k):
    n, rule = t.role(k)
    return t.marker(n).with_name(f"deletion-{key(n, rule)}.json")


def config(k):
    n, rule = t.role(k)
    return {
        **t.spec(n),
        "version_cost": 1,
        "rule": rule,
        "examples": 136,
        "positions": r.pg.SAMPLES,
        "ridge": r.RIDGE,
        "active": b.f.WIDTH,
        "batch_size": b.BLOCK,
        "repeat": x.PANELS["repeat"][2],
        "quantizer": checksum(b.f.o.LIB),
        "previous": read(marker(key(24, rule)))["digest"] if n == 14 else None,
    }


def penalties(inputs, ridge=r.RIDGE):
    energy = inputs.square().sum(0)
    return ridge * energy.clamp_min(0.01 * energy.mean()) + 1e-10


def solve(inputs, original, output, d, *, scores=True):
    """Fit the retained columns in sample coordinates and optionally price each deletion."""
    import torch

    if (
        inputs.ndim != 2
        or original.ndim != 2
        or not inputs.numel()
        or output.shape != (len(inputs), len(original))
        or inputs.shape[1] != original.shape[1]
        or d.shape != (inputs.shape[1],)
        or not (d > 0).all()
    ):
        raise ValueError("Invalid ridge problem")
    scale = d.rsqrt()
    z = inputs * scale
    gram = z @ z.T
    gram.diagonal().add_(1)
    factor = torch.linalg.cholesky(gram)
    resid = output - inputs @ original.T
    dual = torch.cholesky_solve(resid, factor)
    weight = original + (dual.T @ z) * scale
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite reconstruction")
    if not scores:
        return weight, None
    # H^-1 = D^-1/2 (I - Z' (I + ZZ')^-1 Z) D^-1/2.
    whitened = torch.linalg.solve_triangular(factor, z, upper=False)
    remainder = 1 - whitened.square().sum(0)
    increase = d * (weight.square().sum(0) / remainder - original.square().sum(0))
    if not (remainder > 0).all() or not torch.isfinite(increase).all():
        raise ValueError("Invalid deletion cost")
    return weight, increase


def ordered_keep(ids, scores, count):
    import torch

    if (
        scores.shape != ids.shape
        or ids.ndim != 1
        or not 0 < count < len(ids)
        or not (ids[1:] > ids[:-1]).all()
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Bad ranking inputs")
    top = torch.argsort(scores, descending=True, stable=True)[:count]
    return ids.index_select(0, top).sort().values


def compress(inputs, original, width, rule, *, prior=None, block=b.BLOCK):
    """Always use intact inputs, fixed damping and the original target, even after many cuts."""
    import torch

    if (
        rule not in RULES
        or block <= 0
        or width % block
        or not 0 < width < inputs.shape[1]
        or inputs.shape[1] != original.shape[1]
    ):
        raise ValueError("Unexpected channel budget")
    target = inputs @ original.T
    d = penalties(inputs)
    ids = torch.arange(inputs.shape[1], device=inputs.device)
    if prior is not None:
        if (
            prior.ndim != 1
            or not width < len(prior) < len(ids)
            or prior[0] < 0
            or prior[-1] >= len(ids)
            or not (prior[1:] > prior[:-1]).all()
        ):
            raise ValueError("Invalid previous survivors")
        ids = prior

    def problem(indices):
        return (
            inputs.index_select(1, indices),
            original.index_select(1, indices),
            target,
            d[indices],
        )

    if rule == "refresh":
        while len(ids) > width:
            _, scores = solve(*problem(ids))
            remaining = ((len(ids) - 1) // block) * block
            ids = ordered_keep(ids, scores, remaining)
    else:
        if rule == "impact":
            scores = inputs.square().sum(0) * original.square().sum(0)
        else:
            _, scores = solve(inputs, original, target, d)
        ids = ordered_keep(ids, scores[ids], width)
    small, base, y, penalty = problem(ids)
    fitted, _ = solve(small, base, y, penalty, scores=False)
    return ids, fitted


def validate_indices(values, width, active, count, previous=None):
    if len(values) != count or previous is not None and len(previous) != count:
        raise ValueError("Missing layer plans")
    for i, ids in enumerate(values):
        if (
            len(ids) != width
            or not all(type(j) == int for j in ids)
            or ids != sorted(set(ids))
            or ids[0] < 0
            or ids[-1] >= active
            or previous is not None
            and not set(ids) <= set(previous[i])
        ):
            raise ValueError("Inconsistent channel identity")


def validate(k, cfg, data):
    n, rule = t.role(k)
    parent = read(marker(key(24, rule)))["data"]["indices"] if n == 14 else None
    validate_indices(data["indices"], cfg["width"], cfg["active"], b.f.N, parent)
    if (
        t.path(k).stat().st_size != cfg["bytes"]
        or len(data["sha256"]) != 64
        or len(data["energy"]) != 32
        or any(not 0 < v < math.inf for v in data["energy"])
        or len(data["local"]) != b.f.N
        or any(
            len(row) != 4 or not all(0 <= v < math.inf for v in row) or row[-1] <= 0
            for row in data["local"]
        )
    ):
        raise ValueError("Incomplete channel deployment")
    x.error(data, data["losses"])
    x.error(data, data["unpacked"])
    reference = read(x.marker(n))["results"]["repeat"]
    if data["energy"] != reference["energy"]:
        raise ValueError("Changed reference activations")


def checked(k):
    cfg = config(k)
    doc = read(marker(k))
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed channel experiment")
    data = doc["data"]
    validate(k, cfg, data)
    return {**cfg, **data}


def forward(engine, payload, intact, weights, ids, *, check=False):
    """Reproduce the channel edit with wide activations and with actual narrower layers."""
    import torch
    import torch.nn.functional as F

    body = t.core.backbone_of(engine)

    def change(keep, matrix):
        def apply(module, args, out):
            return F.linear(args[0].index_select(-1, keep), matrix)

        return apply

    if check:
        with ExitStack() as stack:
            for layer, keep, (_, _, matrix) in zip(
                body.layers, ids, weights, strict=True
            ):
                hook = layer.mlp.down_proj.register_forward_hook(change(keep, matrix))
                stack.callback(hook.remove)
            virtual = x.forward(body, payload)
    with t.rollback(engine):
        for layer, matrices in zip(body.layers, weights, strict=True):
            t.core.assign(layer, matrices)
        actual = x.forward(body, payload)
    if not torch.equal(intact, x.forward(body, payload)):
        raise ValueError("Original response changed after restoration")
    if check and not torch.equal(virtual, actual):
        raise ValueError("Wide intervention and physical columns disagree")
    return x.losses(actual, x.differences(intact))


def local_losses(held, original, ids, fitted, decoded):
    values = []
    for x0, (_, _, w), keep, (_, _, v), (_, _, new) in zip(
        held, original, ids, fitted, decoded, strict=True
    ):
        x0 = x0.float()
        y = x0 @ w.float().T
        reduced = x0.index_select(1, keep)
        values.append(
            [
                float((y - reduced @ matrix.float().T).square().sum())
                for matrix in (w.index_select(1, keep), v, new)
            ]
            + [float(y.square().sum())]
        )
    return values


def experiment(engine, g, k, cfg, prior):
    import torch

    import channel_deploy

    ids, points = t.calibration(engine.tok, "cuda")
    if len(ids) != cfg["examples"]:
        raise ValueError("Wrong training set")
    pos = r.pg.sample_points(points[1][-len(ids) :])
    arrays = r.pg.capture(engine, ids, pos)
    original = t.core.remember(engine)
    payload = x.panels(engine.tok, "cuda")["repeat"]
    intact = x.forward(t.core.backbone_of(engine), payload)
    hold = r.pg.capture(engine, *payload)
    active = cfg["active"]
    survivors = []
    edits = []
    for i, ((gate, up, w), samples) in enumerate(zip(original, arrays, strict=True)):
        if (
            w.shape[1] != b.f.PAD
            or samples.shape != (len(ids) * cfg["positions"], b.f.PAD)
            or w[:, active:].count_nonzero()
        ):
            raise ValueError("Unexpected padding or sample count")
        keep, updated = compress(
            samples[:, :active].float(),
            w[:, :active].float(),
            cfg["width"],
            cfg["rule"],
            prior=prior[i] if prior is not None else None,
        )
        edits.append(
            (gate.index_select(0, keep), up.index_select(0, keep), updated.to(w.dtype))
        )
        survivors.append(keep)
        print(k, "Layer", i, len(keep), flush=True)
    survivors = torch.stack(survivors)
    before = forward(engine, payload, intact, edits, survivors)
    parent = g.GGUFReader(str(b.o.path(b.SOURCE)))
    sha, decoded = channel_deploy.write_compact(
        g, parent, cfg, t.path(k), survivors, edits, b.f.PAD, cfg["width"]
    )
    after = forward(engine, payload, intact, decoded, survivors, check=True)
    return {
        "indices": survivors.tolist(),
        "sha256": sha,
        "energy": x.differences(intact).square().sum(1).tolist(),
        "local": local_losses(hold, original, survivors, edits, decoded),
        "unpacked": before,
        "losses": after,
    }


def run(k):
    import torch

    import card_focus

    torch.set_num_threads(2)
    n, rule = t.role(k)
    cfg = config(k)
    x.checked(x.keys(n)[0])
    if checksum(b.o.path(b.SOURCE)) != cfg["parent"]:
        raise ValueError("Changed parent")
    prior = None
    if n == 14:
        prior = torch.tensor(checked(key(24, rule))["indices"], device="cuda")
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, g):
        data = experiment(engine, g, k, cfg, prior)
    if (
        config(k) != cfg
        or checksum(t.path(k)) != data["sha256"]
        or checksum(b.o.path(b.SOURCE)) != cfg["parent"]
    ):
        raise ValueError("Files changed during check")
    validate(k, cfg, data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k)
    print(k, "Verified", x.error(data, data["losses"]), flush=True)


def job(k):
    from campaign import Work

    n, rule = t.role(k)
    deps = [x.marker(n)]
    if n == 14:
        deps.append(marker(key(24, rule)))
    return Work(
        "deletion-cost-" + k,
        marker(k),
        ("./torch-run", "deletion_cost.py", k),
        tuple(deps),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", choices=[k for n in t.WIDTHS for k in keys(n)])
    run(cli.parse_args().file)
