"""Test whether cancellation between individual FFN channels survives packing."""

import math

import capacity_mix as m
from inquiry import write
from skills_probe import digest
from width_study import read

d, t, x = m.w.d, m.t, m.x
b = d.b
ROOT = m.ROOT / "uniform"
DONE = ROOT / "checks.json"
BASE, JOINT, SIGN = m.UNIFORM
SEED = 832019
WIDTH = 4864
LIMIT = 256
SHORT = 32


def config():
    base = m.config()
    cfg = b.spec()
    if (
        not base["parameters"]
        == cfg["parameters"] - (b.WIDTH - WIDTH) * 3 * b.f.HIDDEN * b.f.N
    ):
        raise ValueError("Unexpected parameter budget")
    return {
        **base,
        "joint": 1,
        "parent": cfg["parent"],
        "calibration": t.TOKENS,
        "active": b.f.WIDTH,
        "width": WIDTH,
        "positions": d.r.pg.SAMPLES,
        "quantizer": m.checksum(b.f.o.LIB),
        "seed": SEED,
        "limit": LIMIT,
        "shortlist": SHORT,
    }


def improve(matrix, initial, signs, limit=LIMIT, shortlist=SHORT):
    """Minimize the squared sum of discarded contributions by single swaps."""
    import numpy as np

    n = len(signs)
    if (
        matrix.shape != (n, n)
        or initial.shape != (n,)
        or not initial.any()
        or initial.all()
        or initial.dtype != bool
        or shortlist < 1
        or limit < 0
        or not np.isin(signs, [-1, 1]).all()
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Bad exchange problem")
    drop = initial.copy()
    # z is the signed inner product of every channel with the current residual.
    z = np.einsum("ij,j->i", matrix, drop * signs, dtype=np.float64) * signs
    diag = np.diagonal(matrix).astype(np.float64)
    start = float(z[drop].sum())
    steps = []
    for _ in range(limit):
        restore = np.where(drop, diag - 2 * z, np.inf)
        remove = np.where(drop, np.inf, diag + 2 * z)
        nr, nd = min(int(drop.sum()), shortlist), min(n - int(drop.sum()), shortlist)
        old = np.sort(np.argpartition(restore, nr - 1)[:nr])
        new = np.sort(np.argpartition(remove, nd - 1)[:nd])
        cross = matrix[np.ix_(old, new)] * signs[old, None] * signs[new]
        changes = restore[old, None] + remove[new] - 2 * cross
        a, b0 = np.unravel_index(changes.argmin(), changes.shape)
        delta = float(changes[a, b0])
        if delta >= -max(1e-12, abs(start) * 1e-12):
            break
        i, j = int(old[a]), int(new[b0])
        steps.append([i, j, delta])
        z += signs * (
            matrix[j].astype(np.float64) * signs[j]
            - matrix[i].astype(np.float64) * signs[i]
        )
        drop[i], drop[j] = False, True
    end = float(z[drop].sum())
    if not math.isclose(
        start + sum(v[-1] for v in steps), end, rel_tol=1e-7, abs_tol=1e-7 * abs(start)
    ):
        raise ValueError("Inconsistent interaction costs")
    return drop, steps, start, end


def plans(inputs, weights, width, seed):
    import numpy as np
    import torch

    n = inputs.shape[1]
    if weights.shape[1] != n or not 0 < width < n:
        raise ValueError("Invalid linked rows")
    energy = inputs.square().sum(0) * weights.square().sum(0)
    keep = d.ordered_keep(torch.arange(n, device=inputs.device), energy, width)
    discard = np.ones(n, dtype=bool)
    discard[keep.cpu().numpy()] = False
    # The product is an inner product of flattened per-channel outputs.
    gram = (inputs.T @ inputs) * (weights.T @ weights)
    gram = ((gram + gram.T) * 0.5).cpu().numpy()
    ids, stats = {}, {}
    for key in m.UNIFORM:
        signs = (
            np.random.default_rng(seed).choice([-1.0, 1.0], size=n)
            if key == SIGN
            else np.ones(n)
        )
        if key == BASE:
            mask, steps = discard, []
        else:
            mask, steps, start, end = improve(gram, discard, signs)
        removed = torch.as_tensor(np.flatnonzero(mask), device=inputs.device)
        ids[key] = torch.as_tensor(np.flatnonzero(~mask), device=inputs.device)
        a, w = inputs.index_select(1, removed), weights.index_select(1, removed)
        true = float((a @ w.T).square().sum())
        signed = true
        if key == SIGN:
            direction = a.new_tensor(signs[mask])
            signed = float(((a * direction) @ w.T).square().sum())
        if key != BASE and not math.isclose(signed, end, rel_tol=3e-5, abs_tol=1e-7):
            raise ValueError("Direct deletion disagrees with exchange objective")
        stats[key] = {
            "steps": steps,
            "initial": true if key == BASE else start,
            "final": signed,
            "actual": true,
        }
    return ids, stats


def select(engine, original, cfg):
    import torch

    ids, points = t.calibration(engine.tok, "cuda")
    if len(ids) != 136:
        raise ValueError("Changed calibration size")
    pos = d.r.pg.sample_points(points[1][-len(ids) :])
    samples = d.r.pg.capture(engine, ids, pos)
    indices, checks = {k: [] for k in m.UNIFORM}, {k: [] for k in m.UNIFORM}
    n = cfg["active"]
    for i, (a, (_, _, w)) in enumerate(zip(samples, original, strict=True)):
        if a.shape != (136 * cfg["positions"], b.f.PAD) or w[:, n:].count_nonzero():
            raise ValueError("Changed sample layout or active channels")
        choices, info = plans(
            a[:, :n].float(), w[:, :n].float(), cfg["width"], cfg["seed"] + i
        )
        for k in choices:
            indices[k].append(choices[k])
            checks[k].append(info[k])
        print("Layer", i, *[len(info[k]["steps"]) for k in m.UNIFORM], flush=True)
    return {k: torch.stack(v) for k, v in indices.items()}, checks


def deploy(engine, gg, cfg, *, destinations=None, control_check=None):
    if destinations is None:
        destinations = {k: m.path(k) for k in m.UNIFORM}
    if set(destinations) != set(m.UNIFORM) or len(set(destinations.values())) != 3:
        raise ValueError("Expected three separate destinations")
    original = t.core.remember(engine)
    indices, checks = select(engine, original, cfg)
    return pack_selected(
        engine, gg, cfg, destinations, indices, checks, control_check=control_check
    )


def pack_selected(
    engine, gg, cfg, destinations, indices, checks, *, control_check=None
):
    import channel_deploy

    if (
        not indices
        or set(destinations) != set(indices)
        or set(indices) != set(checks)
        or len(set(destinations.values())) != len(indices)
    ):
        raise ValueError("Missing or repeated deployment")
    original = t.core.remember(engine)
    # Freeze the cut before accessing the comparison pairs.
    batch = x.panels(engine.tok, "cuda")["repeat"]
    intact = x.forward(t.core.backbone_of(engine), batch)
    held = d.r.pg.capture(engine, *batch)
    parent = gg.GGUFReader(str(b.o.path(b.SOURCE)))
    energy = x.differences(intact).square().sum(1).tolist()
    files = {}
    for k, keep in indices.items():
        edit = [
            (g.index_select(0, idx), u.index_select(0, idx), w.index_select(1, idx))
            for (g, u, w), idx in zip(original, keep, strict=True)
        ]
        before = d.forward(engine, batch, intact, edit, keep)
        sha, decoded = channel_deploy.write_compact(
            gg, parent, cfg, destinations[k], keep, edit, b.f.PAD, cfg["width"]
        )
        after = d.forward(engine, batch, intact, decoded, keep, check=True)
        files[k] = {
            "sha256": sha,
            "widths": [cfg["width"]] * m.COUNT,
            "bytes": destinations[k].stat().st_size,
            "parameters": cfg["parameters"],
            "indices": keep.tolist(),
            "layers": checks[k],
            "unpacked": before,
            "losses": after,
            "local": d.local_losses(held, original, keep, edit, decoded),
        }
        if k == BASE and control_check is not None:
            files[k]["prior_local"] = control_check(held, original, keep, edit, decoded)
        print("Verified", k, x.error({"energy": energy}, after), flush=True)
        del edit, decoded
    return {"files": files, "energy": energy}


def replay(base, steps, active):
    chosen = set(base)
    for i, j, delta in steps:
        if not (
            type(i) is type(j) is int
            and 0 <= i < active
            and i not in chosen
            and j in chosen
            and -math.inf < delta < 0
        ):
            raise ValueError("Invalid channel exchange")
        chosen.remove(j)
        chosen.add(i)
    return sorted(chosen)


def validate(data, cfg, *, paths=None):
    width = cfg["width"]
    if paths is None:
        if width != WIDTH:
            raise ValueError("Unexpected uniform width")
        paths = {k: m.path(k) for k in m.UNIFORM}
    if width not in (WIDTH, b.WIDTH) or set(paths) != set(m.UNIFORM):
        raise ValueError("Unknown transfer width or missing files")
    files = data["files"]
    if set(files) != set(m.UNIFORM) or len(
        {v["sha256"] for v in files.values()}
    ) != len(files):
        raise ValueError("Incomplete or repeated uniform deployments")
    if data["energy"] != read(x.marker(24))["results"]["repeat"]["energy"]:
        raise ValueError("Changed intact reference")
    ranked = {n: d.checked(d.key(n, "impact"))["indices"] for n in (14, 24)}
    for k, meta in files.items():
        if (
            meta["bytes"] != cfg["bytes"]
            or paths[k].stat().st_size != cfg["bytes"]
            or len(meta["sha256"]) != 64
            or meta["parameters"] != cfg["parameters"]
            or meta["widths"] != [width] * m.COUNT
        ):
            raise ValueError("Unmatched deployment budget")
        d.validate_indices(meta["indices"], width, cfg["active"], m.COUNT)
        if k == BASE:
            for small, medium, large in zip(
                ranked[14], meta["indices"], ranked[24], strict=True
            ):
                if not (set(small) < set(medium) <= set(large)) or (
                    width == b.WIDTH and medium != large
                ):
                    raise ValueError("Individual ranking changed")
        for base, ref, ids, layer, local in zip(
            files[BASE]["indices"],
            files[BASE]["layers"],
            meta["indices"],
            meta["layers"],
            meta["local"],
            strict=True,
        ):
            steps = layer["steps"]
            if (
                len(steps) > (0 if k == BASE else LIMIT)
                or replay(base, steps, cfg["active"]) != ids
                or any(
                    not 0 < layer[name] < math.inf
                    for name in ("initial", "final", "actual")
                )
                or not math.isclose(
                    layer["initial"] + sum(v[2] for v in steps),
                    layer["final"],
                    rel_tol=3e-5,
                )
                or k != SIGN
                and layer["actual"] != layer["final"]
                or k == JOINT
                and not math.isclose(layer["initial"], ref["initial"], rel_tol=3e-5)
            ):
                raise ValueError("Exchange validation failed")
            if (
                len(local) != 4
                or local[0] != local[1]
                or not all(0 < v < math.inf for v in local)
            ):
                raise ValueError("Unexpected local loss or refit")
        for metric in ("unpacked", "losses"):
            x.error(data, meta[metric])


def checked():
    doc = read(DONE)
    cfg = config()
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed uniform channel experiment")
    validate(doc["data"], cfg)
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "uniform-selection",
        DONE,
        ("./torch-run", "channel_joint.py"),
        (m.DONE, x.marker(24)),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    if m.checksum(b.o.path(b.SOURCE)) != cfg["parent"]:
        raise ValueError("Wrong source file")
    with torch.no_grad(), card_focus.deployed(b.SOURCE) as (engine, gg):
        data = deploy(engine, gg, cfg)
    if (
        config() != cfg
        or m.checksum(b.o.path(b.SOURCE)) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Files changed during channel search")
    validate(data, cfg)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
