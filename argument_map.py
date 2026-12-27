"""Estimate the effect of each attention head on selecting, versus copying, a name."""

import argparse

from argument_study import PREFIX, ROOT, initial, key_ids, panel, protocol
from binding_margin import jacobian, values
from binding_probe import DEPTH, HEADS, gated
from core_fit import layers_of
from dispatch_probe import by_layer, select
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from transfer import batch, encode
from width_study import SEEDS, read

RADIUS = 0.5
DAMPING = 0.1
PROTECT = 4.0


def batches(tok, split, device="cuda"):
    import torch

    qs = panel(split)
    result = []
    pre = tok.encode(PREFIX, add_special_tokens=False)
    for j in range(0, len(qs), 24):
        samples = []
        ids = []
        for i, q in enumerate(qs[j : j + 24]):
            if i % 8 >= 6:
                continue
            a, b = key_ids(tok, (q.a, q.b))
            x, y = encode(tok, q.training())
            wanted = a if q.gold.split()[1] == q.a else b
            if y != pre + [wanted, tok.eos_token_id]:
                raise ValueError("Name boundary changed")
            samples.append((x + pre, [wanted]))
            ids.append((a, b))
        for k in range(0, len(samples), 6):
            group = [x for x, _ in samples[k + 2 : k + 6]]
            changes = [
                sum(m != n for m, n in zip(group[0], x, strict=True)) for x in group
            ]
            if changes != [0, 1, 2, 3]:
                raise ValueError("Unmatched counterfactuals")
        data, (ix, loc, _) = batch(samples, tok.pad_token_id, device)
        a, b = torch.tensor(ids, device=device).T
        result.append((data, ix, loc, a, b))
    return result


def contrasts(x):
    # The A versus B margin changes sign as the instruction changes. Averaging
    # both orders also cancels a command-independent first-position preference.
    if len(x) % 6:
        raise ValueError("Incomplete sets")
    a, b, ab, ba, cd, dc = x.reshape(-1, 6, *x.shape[1:]).unbind(1)
    return (a - b) / 2, ((ab - ba) - (cd - dc)) / 4


def guide():
    data = read(ROOT / "teacher/margins.json")
    ids = [q.uid for i, q in enumerate(panel("fit")) if 2 <= i % 8 < 6]
    if (
        data["model"] != path_for("teacher").name
        or data["protocol"] != protocol("fit")
        or [r["uid"] for r in data["rows"]] != ids
    ):
        raise ValueError("Wrong teacher or training examples")
    return data


def target(data):
    import torch

    x = torch.tensor([r["difference"] for r in data["rows"]], dtype=torch.float64).view(
        -1, 4
    )
    if not torch.isfinite(x).all():
        raise ValueError("Bad teacher values")
    return (x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3]) / 4


def matched_solution(x, y, guard):
    import torch

    if (
        x.shape != guard.shape
        or y.shape != (len(x),)
        or not all(torch.isfinite(z).all() for z in (x, y, guard))
    ):
        raise ValueError("Unaligned fit")
    task = x.T @ x
    protect = guard.T @ guard
    strength = task.diagonal().mean()
    slope = protect.diagonal().mean()
    if not strength > 0 or not slope > 0:
        raise ValueError("Insufficient sensitivity")
    a = task + protect * (PROTECT * strength / slope)
    a.diagonal().add_(DAMPING * strength)
    v = torch.linalg.solve(a, x.T @ y)
    if not torch.isfinite(v).all() or v.norm() < 1e-10:
        raise ValueError("Missing intervention direction")
    return v * (RADIUS / v.norm())


def fit(z, dz, teacher, sites=None):
    _, observed = contrasts(z)
    solo, choice = contrasts(dz)
    if teacher.shape != observed.shape:
        raise ValueError("Teacher misalignment")
    if sites is None:
        sites = select(choice.reshape(-1, DEPTH, HEADS))
    assignments = {}
    for arm in ("teacher", "rotated", "constant", "random", "weak"):
        group = sites[arm if arm in ("random", "weak") else "selected"]
        by_layer(group)
        idx = [i * HEADS + h for i, h, _ in group]
        desired = teacher.roll(1) if arm == "rotated" else teacher
        if arm == "constant":
            desired = teacher.mean().expand_as(teacher)
        v = matched_solution(choice[:, idx], desired - observed, solo[:, idx])
        entries = [[i, h, float(g)] for (i, h, _), g in zip(group, v, strict=True)]
        assignments[arm] = entries
    assignments["reverse"] = [[i, h, -g] for i, h, g in assignments["teacher"]]
    return sites, assignments


def gains(entries, device):
    import torch

    by_layer([[i, j, 1] for i, j, _ in entries])
    scale = torch.ones(DEPTH, 1, HEADS, device=device)
    for i, h, x in entries:
        scale[i, 0, h] += x
    if (
        not torch.isfinite(scale).all()
        or abs(float((scale - 1).norm()) - RADIUS) > 1e-5
    ):
        raise ValueError("Unequal gain budget")
    return scale


def meta(seed):
    return {
        "source": read(LAB / initial(seed) / "export.json")["digest"],
        "seed": seed,
        "guide": digest(guide()),
        "replicate": protocol("replicate"),
        "radius": RADIUS,
        "damping": DAMPING,
        "protect": PROTECT,
    }


def measure(engine, chunks):
    import torch

    x = torch.cat([values(engine, b) for b in chunks]).cpu()
    return torch.stack(contrasts(x), dim=1)


def run(seed):
    import torch

    engine, fp = load_checked(initial(seed))
    engine.model.requires_grad_(False)
    info = meta(seed)
    if info["source"] != fp:
        raise RuntimeError("Checkpoint mismatch")
    z, dz = jacobian(engine, batches(engine.tok, "fit"))
    ref = target(guide())
    fixed = (
        None if seed == SEEDS[0] else read(ROOT / str(SEEDS[0]) / "scan.json")["sites"]
    )
    sites, edits = fit(z, dz, ref, fixed)
    data = batches(engine.tok, "replicate")
    arms = {}
    with torch.no_grad():
        before = measure(engine, data)
        for arm, edit in edits.items():
            scale = gains(edit, "cuda")
            change = dz @ (scale.cpu().double() - 1).flatten()
            with gated(layers_of(engine), scale):
                diff = measure(engine, data) - before
            if not torch.equal(before, measure(engine, data)):
                raise RuntimeError("Activation rollback failed")
            arms[arm] = {
                "edit": edit,
                "predicted": [float(v.mean()) for v in contrasts(change)],
                "delta": diff.tolist(),
            }
            print(arm, arms[arm]["predicted"], diff.mean(0).tolist(), flush=True)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Weights changed")
    write(
        ROOT / str(seed) / "scan.json",
        {
            "meta": info,
            "sites": sites,
            "arms": arms,
            "student": contrasts(z)[1].tolist(),
            "teacher": ref.tolist(),
            "baseline": before.tolist(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
