"""Choose FFN channels by the loss after best replacement by the remaining channels."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import projection_exchange as x
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, r = x.t, x.r
b = t.b
RULES = ("impact", "once", "refresh")
CONTROLS = ("rawindividual", "sameblock", "recode")


def key(n, rule):
    if rule not in RULES + CONTROLS or n not in t.WIDTHS:
        raise ValueError("Unknown channel ranking")
    return f"track-{n}-{rule}"


def keys(n):
    return [key(n, rule) for rule in RULES]


def controls(n):
    return [key(n, rule) for rule in CONTROLS]


def candidates(n):
    return keys(n) + controls(n)


def block_indices(drops, count=b.COUNT, block=b.BLOCK):
    """Copy the existing ordering of surviving rows, excluding the padded final group."""
    if any(
        not row or row[-1] != count - 1 or row[0] < 0 or row != sorted(set(row))
        for row in drops
    ):
        raise ValueError("Invalid or padded block survivors")
    return [
        [
            i
            for j in range(count)
            if j not in removed
            for i in range(j * block, (j + 1) * block)
        ]
        for removed in drops
    ]


def locked(n, rule):
    if rule == "rawindividual":
        return checked(key(n, "impact"))["indices"]
    if rule in ("sameblock", "recode"):
        return block_indices(t.checked(r.pg.base(n))["drop"])
    raise ValueError("No frozen channel plan")


def marker(k):
    n, rule = t.role(k)
    return t.marker(n).with_name(f"deletion-{key(n, rule)}.json")


def config(k):
    n, rule = t.role(k)
    parent = None
    if rule in CONTROLS:
        parent = digest(locked(n, rule))
    elif n == 14:
        parent = read(marker(key(24, rule)))["digest"]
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
        "previous": parent,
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
    parent = None
    if rule in CONTROLS:
        if digest(data["indices"]) != cfg["previous"]:
            raise ValueError("Control changed channel selection")
        if rule == "recode" and data["sha256"] != r.checked(k)["sha256"]:
            raise ValueError("Mismatched earlier block export")
        if rule != "sameblock" and any(a != v for a, v, _, _ in data["local"]):
            raise ValueError("Unfitted control changed the original columns")
    elif n == 14:
        parent = read(marker(key(24, rule)))["data"]["indices"]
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


def fixed_columns(inputs, original, indices, rule):
    if rule not in CONTROLS:
        raise ValueError("Unknown control")
    selected = original.index_select(1, indices)
    if rule != "sameblock":
        return selected
    fitted, _ = solve(
        inputs.index_select(1, indices),
        selected,
        inputs @ original.T,
        penalties(inputs)[indices],
        scores=False,
    )
    return fitted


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
        inputs = samples[:, :active].float()
        initial = w[:, :active].float()
        if cfg["rule"] in CONTROLS:
            keep = prior[i]
            updated = fixed_columns(inputs, initial, keep, cfg["rule"])
        else:
            keep, updated = compress(
                inputs,
                initial,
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
    with ExitStack() as stack:
        dest = t.path(k)
        if cfg["rule"] == "recode":
            # This file already exists. Require byte-exact reproduction without overwriting it.
            folder = stack.enter_context(TemporaryDirectory(dir=t.ROOT))
            dest = Path(folder) / dest.name
        sha, decoded = channel_deploy.write_compact(
            g, parent, cfg, dest, survivors, edits, b.f.PAD, cfg["width"]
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
    if rule in CONTROLS:
        prior = torch.tensor(locked(n, rule), device="cuda")
    elif n == 14:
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
    if rule in CONTROLS:
        deps.append(marker(key(n, "impact")))
    elif n == 14:
        deps.append(marker(key(24, rule)))
    return Work(
        "deletion-cost-" + k,
        marker(k),
        ("./torch-run", "deletion_cost.py", k),
        tuple(deps),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", choices=[k for n in t.WIDTHS for k in candidates(n)])
    run(cli.parse_args().file)
