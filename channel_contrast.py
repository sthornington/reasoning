"""Match changes between states while removing linked FFN channels."""

import argparse
import math

import channel_joint as j
import channel_wide as wide
from inquiry import write
from skills_probe import digest
from width_study import read

m = j.m
SOURCES = {19: j, 24: wide}


def keys(n):
    if n not in SOURCES:
        raise ValueError("Unknown control width")
    return (f"contrast-{n}-paired", f"contrast-{n}-rotated")


PAIRED = tuple(keys(n)[0] for n in SOURCES)
GROUP = {k: n for n in SOURCES for k in keys(n)}


def marker(n):
    keys(n)
    return j.ROOT / f"contrast-{n}.json"


def config(n, ref):
    base = SOURCES[n].config()
    if base["width"] != 256 * n or base["positions"] != 16:
        raise ValueError("Unexpected sampling or packing")
    return {**base, "contrast": 1, "reference": digest(ref), "variants": list(keys(n))}


def groups(ordinary, start, rotated):
    """All columns from one forward pass. Only the partner indices change."""
    import torch

    if (
        ordinary.ndim != 2
        or ordinary.shape[0] != 136 * 16
        or start.shape != (64, ordinary.shape[1])
    ):
        raise ValueError("Invalid prefix positions")
    last = ordinary[15::16]

    def pairs(rows):
        partner = rows[1::2]
        if rotated:
            partner = partner.unflatten(0, (8, 4)).roll(-1, 1).flatten(0, 1)
        return rows[::2] - partner

    a, b, c = last[64:].split(24)
    tools = torch.cat([b, c]).unflatten(0, (2, 24))
    if rotated:
        tools = tools.roll(-2, 1)
    return (
        ordinary,
        pairs(start),
        pairs(last[:64]),
        torch.cat([a - tools[0], b - tools[1]]),
    )


def errors(rows, w, dropped):
    import numpy as np
    import torch

    ids = torch.as_tensor(np.flatnonzero(dropped), device=w.device)
    weights = w.index_select(1, ids).T
    out = [float((v.index_select(1, ids) @ weights).square().sum()) for v in rows]
    if not all(0 < v < math.inf for v in out):
        raise ValueError("Invalid deletion energy")
    return out


def objective(ratios):
    if len(ratios) != 4 or any(not 0 < v < math.inf for v in ratios):
        raise ValueError("Invalid normalized loss")
    return ratios[0] + sum(ratios[1:]) / 3


def ratios(rows, weights, mask, initial):
    return [v / z for v, z in zip(errors(rows, weights, mask), initial, strict=True)]


def plans(ordinary, start, weights, base, joint):
    import numpy as np
    import torch

    n = ordinary.shape[1]
    energy = ordinary.square().sum(0) * weights.square().sum(0)
    keep = j.d.ordered_keep(torch.arange(n, device=ordinary.device), energy, len(base))
    if keep.tolist() != base:
        raise ValueError("Individual calibration changed")

    def mask(ids):
        dropped = np.ones(n, dtype=bool)
        dropped[ids] = False
        return dropped

    initial = mask(base)
    true = groups(ordinary, start, False)
    scale = errors(true, weights, initial)
    reference = ratios(true, weights, mask(joint), scale)
    weight_gram = weights.T @ weights
    for rotated in (False, True):
        rows = groups(ordinary, start, True) if rotated else true
        normalizers = errors(rows, weights, initial) if rotated else scale
        inputs = torch.cat(
            [
                v / math.sqrt(z * factor)
                for v, z, factor in zip(rows, normalizers, (1, 3, 3, 3), strict=True)
            ]
        )
        gram = (inputs.T @ inputs) * weight_gram
        matrix = ((gram + gram.T) * 0.5).cpu().numpy()
        drop, steps, before, after = j.improve(matrix, initial, np.ones(n))
        fitted = ratios(rows, weights, drop, normalizers)
        if not math.isclose(before, 2, rel_tol=3e-5) or not math.isclose(
            after, objective(fitted), rel_tol=3e-5
        ):
            raise ValueError("Direct deletion disagrees with predicted cost")
        yield (
            torch.as_tensor(np.flatnonzero(~drop), device=ordinary.device),
            {
                "steps": steps,
                "initial": before,
                "final": after,
                "fitted": fitted,
                "matched": ratios(true, weights, drop, scale) if rotated else fitted,
                "joint": reference,
            },
        )


def select(engine, n, ref, cfg):
    import torch

    ids, points = j.t.calibration(engine.tok, "cuda")
    samples = j.d.r.pg.sample_points(points[1][64:])
    pos = tuple(torch.cat([a, v[:64]]) for a, v in zip(samples, points, strict=True))
    if len(ids) != 136 or not torch.equal(
        points[0][64:], torch.arange(136, device=ids.device)
    ):
        raise ValueError("Unexpected calibration layout")
    captured = j.d.r.pg.capture(engine, ids, pos)
    indices, checks = ({k: [] for k in keys(n)} for _ in range(2))
    active = cfg["active"]
    for i, (a, (_, _, w), base, joint) in enumerate(
        zip(
            captured,
            j.t.core.remember(engine),
            ref["files"][j.BASE]["indices"],
            ref["files"][j.JOINT]["indices"],
            strict=True,
        )
    ):
        if a.shape != (136 * 16 + 64, j.b.f.PAD) or w[:, active:].count_nonzero():
            raise ValueError("Changed padded channels or positions")
        v = a[:, :active].float()
        choices = plans(v[:-64], v[-64:], w[:, :active].float(), base, joint)
        for k, (idx, info) in zip(keys(n), choices, strict=True):
            indices[k].append(idx)
            checks[k].append(info)
        print("Layer", i, *(len(checks[k][-1]["steps"]) for k in keys(n)), flush=True)
    return {k: torch.stack(v) for k, v in indices.items()}, checks


def validate(data, cfg, n, ref):
    files = data["files"]
    paired, rotated = keys(n)
    if set(files) != {paired, rotated} or data["energy"] != ref["energy"]:
        raise ValueError("Unmatched sources or arms")
    if len({v["sha256"] for v in [*files.values(), *ref["files"].values()]}) != 5:
        raise ValueError("Duplicate deployments")
    base = ref["files"][j.BASE]["indices"]
    for k, meta in files.items():
        if (
            meta["bytes"] != cfg["bytes"]
            or m.path(k).stat().st_size != cfg["bytes"]
            or meta["parameters"] != cfg["parameters"]
            or meta["widths"] != [cfg["width"]] * m.COUNT
            or len(meta["sha256"]) != 64
        ):
            raise ValueError("Changed physical budget")
        j.d.validate_indices(meta["indices"], cfg["width"], cfg["active"], m.COUNT)
        for start, end, layer, same, local in zip(
            base,
            meta["indices"],
            meta["layers"],
            files[paired]["layers"],
            meta["local"],
            strict=True,
        ):
            steps = layer["steps"]
            if (
                len(steps) > cfg["limit"]
                or j.replay(start, steps, cfg["active"]) != end
                or not math.isclose(layer["initial"], 2, rel_tol=3e-5)
                or not math.isclose(
                    layer["final"],
                    layer["initial"] + sum(v[2] for v in steps),
                    rel_tol=1e-7,
                )
                or not math.isclose(
                    layer["final"], objective(layer["fitted"]), rel_tol=3e-5
                )
                or layer["joint"] != same["joint"]
                or (k == paired and layer["fitted"] != layer["matched"])
                or len(local) != 4
                or local[0] != local[1]
                or not all(0 < v < math.inf for v in local)
            ):
                raise ValueError("Invalid exchange or refit")
            objective(layer["matched"])
            objective(layer["joint"])
        for field in ("unpacked", "losses"):
            j.x.error(data, meta[field])


def checked(n):
    ref = SOURCES[n].checked()
    cfg = config(n, ref)
    doc = read(marker(n))
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed contrast study")
    validate(doc["data"], cfg, n, ref)
    return doc["data"]


def job(n):
    from campaign import Work

    return Work(
        f"contrast-{n}-selection",
        marker(n),
        ("./torch-run", "channel_contrast.py", str(n)),
        (SOURCES[n].DONE,),
    )


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ref = SOURCES[n].checked()
    cfg = config(n, ref)
    source = j.b.o.path(j.b.SOURCE)
    if m.checksum(source) != cfg["parent"]:
        raise ValueError("Wrong parent")
    destinations = {k: m.path(k) for k in keys(n)}
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        indices, checks = select(engine, n, ref, cfg)
        data = j.pack_selected(engine, gg, cfg, destinations, indices, checks)
    if (
        cfg != config(n, SOURCES[n].checked())
        or m.checksum(source) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Changed input or export")
    validate(data, cfg, n, ref)
    write(marker(n), {"config": cfg, "data": data, "digest": digest(data)})
    checked(n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=SOURCES)
    run(parser.parse_args().n)
