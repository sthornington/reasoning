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
SHIFT = 16


def keys(n, *, timing=False):
    if n not in SOURCES:
        raise ValueError("Unknown control width")
    if timing:
        return (f"timing-{n}-decision", f"timing-{n}-earlier")
    return (f"contrast-{n}-paired", f"contrast-{n}-rotated")


PAIRED = tuple(keys(n)[0] for n in SOURCES)
GROUP = {k: n for n in SOURCES for k in keys(n)}
DECISIONS = tuple(keys(n, timing=True)[0] for n in SOURCES)
TIMING = {k: n for n in SOURCES for k in keys(n, timing=True)}


def marker(n, *, timing=False):
    keys(n)
    prefix = "timing" if timing else "contrast"
    return j.ROOT / f"{prefix}-{n}.json"


def config(n, ref, *, previous=None):
    base = SOURCES[n].config()
    if base["width"] != 256 * n or base["positions"] != 16:
        raise ValueError("Unexpected sampling or packing")
    cfg = {**base, "contrast": 1, "reference": digest(ref), "variants": list(keys(n))}
    if previous is not None:
        cfg.update(
            shift=SHIFT,
            comparison=digest(previous),
            variants=list(keys(n, timing=True)),
        )
    return cfg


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


def states(ordinary, endpoints):
    """Equal weight to each end of a transition, including the shared middle state."""
    import torch

    if endpoints.shape != (200, ordinary.shape[1]):
        raise ValueError("Incomplete endpoint groups")
    question, answer, a, b, c = endpoints.split((64, 64, 24, 24, 24))
    return ordinary, question, answer, torch.cat([a, b, b, c])


def positions(points, *, timing):
    import torch

    idx, pos = points
    if (
        idx.shape != (200,)
        or pos.shape != idx.shape
        or not torch.equal(
            idx, torch.cat([torch.arange(n, device=idx.device) for n in (64, 136)])
        )
    ):
        raise ValueError("Unexpected calibration layout")
    sampled = j.d.r.pg.sample_points(pos[64:])
    rows, cols = tuple(
        torch.cat([a, v[:64]]) for a, v in zip(sampled, points, strict=True)
    )
    if not timing:
        return rows, cols
    if (pos < SHIFT).any():
        raise ValueError("Cannot shift before the beginning of the sequence")
    return torch.cat([rows, idx]), torch.cat([cols, pos - SHIFT])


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


def plans(ordinary, start, weights, base, joint, *, earlier=None):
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
    if earlier is None:
        variants = (true, groups(ordinary, start, True))
    else:
        endpoints = torch.cat([start, ordinary[15::16]])
        variants = (states(ordinary, endpoints), states(ordinary, earlier))
    for rows in variants:
        normalizers = scale if rows is true else errors(rows, weights, initial)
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
                "matched": fitted
                if rows is true
                else ratios(true, weights, drop, scale),
                "joint": reference,
            },
        )


def select(engine, n, ref, cfg):
    import torch

    ids, points = j.t.calibration(engine.tok, "cuda")
    timing = "shift" in cfg
    pos = positions(points, timing=timing)
    if len(ids) != 136:
        raise ValueError("Unexpected calibration layout")
    captured = j.d.r.pg.capture(engine, ids, pos)
    indices, checks = ({k: [] for k in cfg["variants"]} for _ in range(2))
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
        if a.shape != (len(pos[0]), j.b.f.PAD) or w[:, active:].count_nonzero():
            raise ValueError("Changed padded channels or positions")
        v = a[:, :active].float()
        cut = 136 * cfg["positions"]
        choices = plans(
            v[:cut],
            v[cut : cut + 64],
            w[:, :active].float(),
            base,
            joint,
            earlier=v[cut + 64 :] if timing else None,
        )
        for k, (idx, info) in zip(cfg["variants"], choices, strict=True):
            indices[k].append(idx)
            checks[k].append(info)
        print("Layer", i, *(len(checks[k][-1]["steps"]) for k in indices), flush=True)
    return {k: torch.stack(v) for k, v in indices.items()}, checks


def validate(data, cfg, n, ref, *, previous=None):
    files = data["files"]
    first, control = keys(n, timing=previous is not None)
    if set(files) != {first, control} or data["energy"] != ref["energy"]:
        raise ValueError("Unmatched sources or arms")
    all_files = [*files.values(), *ref["files"].values()]
    comparison = files[first]
    if previous is not None:
        comparison = previous["files"][keys(n)[0]]
        all_files.extend(previous["files"].values())
    if len({v["sha256"] for v in all_files}) != len(all_files):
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
            comparison["layers"],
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
                or (k == keys(n)[0] and layer["fitted"] != layer["matched"])
                or len(local) != 4
                or local[0] != local[1]
                or not all(0 < v < math.inf for v in local)
            ):
                raise ValueError("Invalid exchange or refit")
            objective(layer["matched"])
            objective(layer["joint"])
        for field in ("unpacked", "losses"):
            j.x.error(data, meta[field])


def checked(n, *, timing=False):
    ref = SOURCES[n].checked()
    previous = checked(n) if timing else None
    cfg = config(n, ref, previous=previous)
    doc = read(marker(n, timing=timing))
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed contrast study")
    validate(doc["data"], cfg, n, ref, previous=previous)
    return doc["data"]


def job(n, *, timing=False):
    from campaign import Work

    prefix = "timing" if timing else "contrast"
    return Work(
        f"{prefix}-{n}-selection",
        marker(n, timing=timing),
        ("./torch-run", "channel_contrast.py", str(n))
        + (("--timing",) if timing else ()),
        (marker(n) if timing else SOURCES[n].DONE,),
    )


def run(n, *, timing=False):
    import torch

    import card_focus

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ref = SOURCES[n].checked()
    previous = checked(n) if timing else None
    cfg = config(n, ref, previous=previous)
    source = j.b.o.path(j.b.SOURCE)
    if m.checksum(source) != cfg["parent"]:
        raise ValueError("Wrong parent")
    destinations = {k: m.path(k) for k in cfg["variants"]}
    with torch.no_grad(), card_focus.deployed(j.b.SOURCE) as (engine, gg):
        indices, checks = select(engine, n, ref, cfg)
        data = j.pack_selected(engine, gg, cfg, destinations, indices, checks)
    if (
        cfg != config(n, SOURCES[n].checked(), previous=checked(n) if timing else None)
        or m.checksum(source) != cfg["parent"]
        or any(m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items())
    ):
        raise ValueError("Changed input or export")
    validate(data, cfg, n, ref, previous=previous)
    write(
        marker(n, timing=timing), {"config": cfg, "data": data, "digest": digest(data)}
    )
    checked(n, timing=timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=SOURCES)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    run(args.n, timing=args.timing)
