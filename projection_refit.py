"""Refit the surviving packed down projections without changing the channel plan."""

import argparse
import math
import shutil
from contextlib import ExitStack

import packed_gain as pg
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, b, core = pg.t, pg.b, pg.core
RIDGE = 0.05
KINDS = t.REFIT


def keys(n):
    return [f"track-{n}-{tag}" for tag in KINDS]


def marker(n):
    return t.marker(n).with_name(f"refit-{n}.json")


def config(n):
    src = t.checked(pg.base(n))
    return {
        **t.spec(n),
        "cut": src["sha256"],
        "plan": digest(src["drop"]),
        "samples": pg.SAMPLES,
        "ridge": RIDGE,
        "refit_protocol": 1,
    }


def fit(x, weight, target, ridge=RIDGE):
    """Solve standardized ridge on the missing output, in sample coordinates."""
    import torch

    if (
        x.ndim != 2
        or weight.ndim != 2
        or target.shape != (len(x), len(weight))
        or x.shape[1] != weight.shape[1]
        or not 0 < ridge < math.inf
        or min(x.shape) < 1
    ):
        raise ValueError("Invalid refit dimensions or damping")
    x, w, y = x.float(), weight.float(), target.float()
    energy = x.square().sum(0)
    scale = (ridge * energy.clamp_min(0.01 * energy.mean()) + 1e-10).rsqrt()
    z = x * scale
    gram = z @ z.T
    gram.diagonal().add_(1)
    residual = y - x @ w.T
    beta = torch.cholesky_solve(residual, torch.linalg.cholesky(gram))
    result = w + (beta.T @ z) * scale
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite fit")
    return result


def fixed_inputs(x, drop, block=b.BLOCK):
    import torch

    cols = torch.arange(x.shape[1], device=x.device).reshape(-1, block)
    return x.index_select(
        1, cols[[i for i in range(len(cols)) if i not in drop]].flatten()
    )


def project(kind, weight, fixed, current, target):
    if kind == "recode":
        return weight.float()
    if kind == "refrozen":
        return fit(fixed, weight, target)
    if kind == "reflow":
        return fit(current, weight, target)
    raise ValueError("Unknown refit")


def export(engine, g, key, cfg, drops, ids, pos, full):
    """Use each freshly decoded matrix on the same forward pass as its fit."""
    import numpy as np
    import torch

    import bit_tensors

    n, kind = t.role(key)
    src = t.path(pg.base(n))
    path = t.path(key)
    tmp = path.with_suffix(".partial")
    parent = g.GGUFReader(str(src))
    book = {v.name: v for v in parent.tensors}
    targets = [b.f.o.names(i)[-1] for i in range(b.f.N)]
    shutil.copyfile(src, tmp)
    decoded, counts = {}, []
    with (
        t.rollback(engine) as original,
        tmp.open("r+b") as writer,
        ExitStack() as stack,
    ):

        def patch(module, args):
            i = len(counts)
            name = targets[i]
            v = book[name]
            w = module.weight
            if int(v.tensor_type) != b.f.Q3 or not torch.equal(
                w, bit_tensors.decode(v, w.device)
            ):
                raise ValueError("Unexpected source down projection")
            y = full[i].float() @ original[i][2].float().T
            update = project(kind, w, fixed_inputs(full[i], drops[i]), args[0][pos], y)
            data = b.f.pack(update.contiguous().cpu().numpy()).reshape(v.data.shape)
            writer.seek(v.data_offset)
            writer.write(data)
            code = v._replace(data=data)
            w.copy_(bit_tensors.decode(code, w.device))
            decoded[name] = w.detach()
            mask = (v.data != data).reshape(-1, b.f.BLOCK_BYTES).any(1)
            counts.append(int(mask.sum()))
            if i % 5 == 0:
                print("Refit", key, i, counts[-1], flush=True)

        for i, layer in enumerate(core.layers_of(engine)):
            core.assign(layer, t.gather(original[i], drops[i], b.BLOCK))
            stack.callback(layer.mlp.down_proj.register_forward_pre_hook(patch).remove)
        core.backbone_of(engine)(input_ids=ids, use_cache=False)
    saved = g.GGUFReader(str(tmp))
    if (
        len(counts) != b.f.N
        or not all(counts)
        or tmp.stat().st_size != cfg["bytes"]
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
        or bytes(saved.data[: saved.data_offset])
        != bytes(parent.data[: parent.data_offset])
    ):
        raise ValueError("Incomplete refit or changed file layout")
    for v, u in zip(parent.tensors, saved.tensors, strict=True):
        if v.name != u.name or v.data_offset != u.data_offset:
            raise ValueError("Tensor layout changed")
        if v.name in decoded:
            if not torch.equal(decoded[v.name], bit_tensors.decode(u, "cuda")):
                raise ValueError("Forward pass differs from reloaded file")
        elif not np.array_equal(v.data, u.data):
            raise ValueError("Unrelated tensor changed")
    sha = checksum(tmp)
    if path.exists() and checksum(path) != sha:
        raise ValueError("Different previous file")
    tmp.replace(path)
    return sha, counts


def checked(k):
    n, kind = t.role(k)
    if kind not in KINDS:
        raise ValueError("Unknown refit")
    doc = read(marker(n))
    cfg = config(n)
    if doc["config"] != cfg or digest(doc["results"]) != doc["digest"]:
        raise ValueError("Stale refit")
    pg.validate(n, cfg, doc["results"], variants=keys(n))
    return {**cfg, **doc["results"][k]}


def run(n):
    import torch

    import card_focus
    import paired_stream as p
    import stream_balance as bal

    torch.set_num_threads(2)
    cfg = config(n)
    cut = pg.base(n)
    src = t.path(cut)
    prior = t.checked(cut)
    drops = prior["drop"]
    if checksum(src) != cfg["cut"] or checksum(b.o.path(b.SOURCE)) != cfg["parent"]:
        raise ValueError("Refit source changed")
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, g):
        held = {
            "checked": p.encode(engine)["checked"],
            "direct": bal.direct(engine.tok, "cuda"),
        }
        intact = {k: p.run_layers(engine, v)[:2] for k, v in held.items()}
        x = pg.hold(engine, held["checked"])
        before = pg.measure(engine, g, src, drops, x, held, intact)
        if any(before[k] != prior[k] for k in ("tests", "paired")):
            raise ValueError("Changed cut response")
        results = {cut: {**before, "sha256": cfg["cut"], "counts": [0] * b.f.N}}
        ids, points = t.calibration(engine.tok, "cuda")
        if len(ids) != 136 or len(points[0]) != 200:
            raise ValueError("Changed training panel")
        pos = pg.sample_points(points[1][-len(ids) :])
        full = pg.capture(engine, ids, pos)
        for k in keys(n):
            sha, counts = export(engine, g, k, cfg, drops, ids, pos, full)
            probe = pg.measure(engine, g, t.path(k), drops, x, held, intact)
            if checksum(t.path(k)) != sha:
                raise ValueError("Refit changed after replay")
            results[k] = {**probe, "counts": counts, "sha256": sha}
            print(k, sum(counts), probe["tests"], flush=True)
    if checksum(src) != cfg["cut"] or cfg != config(n):
        raise ValueError("Source changed during fit")
    pg.validate(n, cfg, results, variants=keys(n))
    write(marker(n), {"config": cfg, "results": results, "digest": digest(results)})
    checked(keys(n)[0])


def job(n):
    from campaign import Work

    return Work(
        f"projection-refit-{n}",
        marker(n),
        ("./torch-run", "projection_refit.py", str(n)),
        (t.marker(n),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    run(cli.parse_args().n)
