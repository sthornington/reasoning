"""Remove individual FFN channels using residuals from earlier packed layers."""

import math
from contextlib import ExitStack

import channel_joint as j
from inquiry import write
from skills_probe import digest
from width_study import read

m, t = j.m, j.t
MATCH, LOCAL, ROTATE = m.FEEDBACK
DONE = j.ROOT / "feedback.json"


def config(reference):
    return {
        **j.config(),
        "feedback": 1,
        "start": digest(reference["files"][j.BASE]["indices"]),
        "decisions": 200,
        "rotation": t.permute(),
        "methods": list(m.FEEDBACK),
    }


def target(delta, method, rotation):
    if method == LOCAL:
        return delta.new_zeros(delta.shape)
    if method == MATCH:
        return delta
    if (
        method != ROTATE
        or sorted(rotation) != list(range(len(delta)))
        or any(i == k for i, k in enumerate(rotation))
    ):
        raise ValueError("Invalid residual rotation")
    return delta[rotation]


def choose(inputs, weights, delta, initial, *, limit=j.LIMIT, shortlist=j.SHORT):
    """Score binary deletion masks with the residual's linear term on the diagonal."""
    import numpy as np
    import torch

    n = inputs.shape[1]
    if (
        weights.shape[1] != n
        or delta.shape != (len(inputs), len(weights))
        or not 0 < len(initial) < n
        or sorted(set(initial)) != initial
        or initial[0] < 0
        or initial[-1] >= n
    ):
        raise ValueError("Unmatched physical channels")
    gram = (inputs.T @ inputs) * (weights.T @ weights)
    gram.diagonal().sub_(2 * (inputs * (delta @ weights)).sum(0))
    matrix = ((gram + gram.T) * 0.5).cpu().numpy()
    mask = np.ones(n, dtype=bool)
    mask[initial] = False
    drop, steps, start, end = j.improve(matrix, mask, np.ones(n), limit, shortlist)
    constant = float(delta.square().sum())

    def check_cost(selection, predicted):
        ids = torch.as_tensor(np.flatnonzero(selection), device=inputs.device)
        removed = inputs.index_select(1, ids) @ weights.index_select(1, ids).T
        measured = float((delta - removed).square().sum())
        if not math.isclose(measured, constant + predicted, rel_tol=4e-5, abs_tol=1e-7):
            raise ValueError("Channel exchange disagrees with measured deletion")
        return measured

    before, after = check_cost(mask, start), check_cost(drop, end)
    ids = torch.as_tensor(np.flatnonzero(~drop), device=inputs.device)
    return ids, {"steps": steps, "before": before, "after": after, "incoming": constant}


def packed(gg, original, ids):
    """Apply exactly the same Q3 packing and BF16 dequantization as the export."""
    import torch

    gate, up, down = original
    values = down.index_select(1, ids).float().contiguous().cpu().numpy()
    codes = m.f.pack(values)
    decoded = torch.from_numpy(gg.dequantize(codes, gg.GGMLQuantizationType.Q3_K)).to(
        down
    )
    if decoded.shape != values.shape or not torch.isfinite(decoded).all():
        raise ValueError("Invalid compact projection")
    return gate.index_select(0, ids), up.index_select(0, ids), decoded


def fit(
    engine, gg, batch, reference, initial, method, cfg, *, propagate=True, full=False
):
    import torch

    _, points = batch
    layers = t.core.layers_of(engine)
    active = cfg["active"]
    pending, keep, info = [], [], []

    def remember(module, args):
        pending.append(args[0][points].float())

    def intervene(module, args):
        i = len(keep)
        if len(pending) != 1 or module is not layers[i].mlp:
            raise ValueError("Unmatched input residual")
        current = args[0] if full else args[0][points]
        activations = module.act_fn(module.gate_proj(current)) * module.up_proj(current)
        if full:
            activations = activations[points]
        g, u, w = original[i]
        if (
            activations.shape != (cfg["decisions"], m.f.PAD)
            or w[:, active:].count_nonzero()
        ):
            raise ValueError("Wrong calibration shape or padding")
        x = activations[:, :active].float()
        weights = w[:, :active].float()
        delta = pending.pop() + x @ weights.T - reference[i].float()
        if i == 0:
            delta.zero_()
        adjusted = target(delta, method, cfg["rotation"])
        indices, stat = choose(
            x,
            weights,
            adjusted,
            initial[i],
            limit=cfg["limit"],
            shortlist=cfg["shortlist"],
        )
        if propagate:
            compact = packed(gg, (g, u, w), indices)
            t.core.assign(layers[i], compact)
        keep.append(indices)
        info.append(stat)
        print(method, i, len(stat["steps"]), flush=True)

    with t.rollback(engine) as original, ExitStack() as hooks:
        for layer in layers:
            hooks.callback(
                layer.post_attention_layernorm.register_forward_pre_hook(
                    remember
                ).remove
            )
            hooks.callback(layer.mlp.register_forward_pre_hook(intervene).remove)
        states, _ = t.capture(engine, batch)
    if pending or len(keep) != m.COUNT or len(states) != len(reference):
        raise ValueError("Missing layer outputs")
    if not propagate:
        if any(not torch.equal(x, y) for x, y in zip(states, reference, strict=True)):
            raise ValueError("Layer selection changed intact inputs")
        with t.rollback(engine):
            for layer, weights, ids in zip(layers, original, keep, strict=True):
                t.core.assign(layer, packed(gg, weights, ids))
            states, _ = t.capture(engine, batch)
    for stat, x, y in zip(info, states, reference, strict=True):
        stat["packed_loss"] = float((x.float() - y.float()).square().sum())
    return torch.stack(keep), info, states


def experiment(engine, gg, cfg, initial):
    import torch

    batch = t.calibration(engine.tok, "cuda")
    reference = t.capture(engine, batch)[0]
    indices, checks, states = {}, {}, {}
    for k in m.FEEDBACK:
        indices[k], checks[k], states[k] = fit(
            engine, gg, batch, reference, initial, k, cfg
        )
    results = j.pack_selected(
        engine, gg, cfg, {k: m.path(k) for k in indices}, indices, checks
    )
    for k in m.FEEDBACK:
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, k))
            reloaded = t.capture(engine, batch)[0]
            if not all(
                torch.equal(x, y) for x, y in zip(reloaded, states[k], strict=True)
            ):
                raise ValueError("Compact state replay failed for " + k)
    again = t.capture(engine, batch)[0]
    if not all(torch.equal(x, y) for x, y in zip(again, reference, strict=True)):
        raise ValueError("Intact state rollback failed")
    return results


def validate(cfg, data, initial, *, first_layers=None):
    expected = m.FEEDBACK if first_layers is None else first_layers
    if set(data["files"]) != set(expected) or len(data["energy"]) != 32:
        raise ValueError("Missing physical intervention")
    first = None
    for k, info in data["files"].items():
        if (
            info["widths"] != [j.WIDTH] * m.COUNT
            or info["bytes"] != cfg["bytes"]
            or info["parameters"] != cfg["parameters"]
            or len(info["sha256"]) != 64
            or m.path(k).stat().st_size != cfg["bytes"]
        ):
            raise ValueError("Deployment budget changed")
        j.d.validate_indices(info["indices"], j.WIDTH, cfg["active"], m.COUNT)
        for metric in ("unpacked", "losses"):
            j.x.error(data, info[metric])
        for i, (old, ids, v) in enumerate(
            zip(initial, info["indices"], info["layers"], strict=True)
        ):
            if (
                len(v["steps"]) > cfg["limit"]
                or j.replay(old, v["steps"], cfg["active"]) != ids
                or not all(
                    0 <= v[name] < math.inf
                    for name in ("before", "after", "incoming", "packed_loss")
                )
                or not math.isclose(
                    v["before"] + sum(z[2] for z in v["steps"]),
                    v["after"],
                    rel_tol=1e-4,
                    abs_tol=1e-7,
                )
                or (
                    (i == 0 or k == LOCAL or first_layers is not None)
                    and v["incoming"] != 0
                )
            ):
                raise ValueError("Changed exchange history")
        if first_layers is not None:
            first = first_layers[k]
        elif first is None:
            first = info["indices"][0]
        if first != info["indices"][0]:
            raise ValueError("First layer must agree across interventions")
    if len({v["sha256"] for v in data["files"].values()}) != len(expected):
        raise ValueError("Identical physical deployments")


def checked():
    ref = j.checked()
    cfg = config(ref)
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed feedback run")
    validate(cfg, doc["data"], ref["files"][j.BASE]["indices"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "channel-feedback", DONE, ("./torch-run", "channel_feedback.py"), (j.DONE,)
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ref = j.checked()
    cfg = config(ref)
    source = j.b.o.path(j.b.SOURCE)
    if m.checksum(source) != cfg["parent"]:
        raise ValueError("Wrong source")
    initial = ref["files"][j.BASE]["indices"]
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        data = experiment(engine, gg, cfg, initial)
    if (
        cfg != config(j.checked())
        or m.checksum(source) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Source or export changed")
    validate(cfg, data, initial)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
