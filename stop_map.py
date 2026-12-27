"""Find heads controlling whether a numeric field should follow the argument."""

import argparse

from argument_map import DAMPING, RADIUS, gains
from argument_study import initial
from binding_margin import jacobian, values
from binding_probe import DEPTH, HEADS, gated
from core_fit import layers_of
from dispatch_probe import by_layer, select
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB
from stop_study import ROOT, protocol, trials
from transfer import batch, encode
from width_study import SEEDS, read


def batches(tok, split, device="cuda"):
    import torch

    samples = trials(split)
    end = tok.eos_token_id
    space = tok.encode(" ", add_special_tokens=False)
    if len(space) != 1 or space[0] == end:
        raise ValueError("Ambiguous separator")
    chunks = []
    for j in range(0, len(samples), 18):
        inputs = []
        for q in samples[j : j + 18]:
            x, y = encode(tok, {"system": q.system, "user": q.user, "gold": q.gold})
            pre = tok.encode(" " + q.prefix, add_special_tokens=False)
            if y[: len(pre)] != pre or y[len(pre)] != (
                end if q.prefix == q.gold else space[0]
            ):
                raise ValueError("Changed numeric boundary")
            inputs.append((x + pre, [end]))
        for n in range(0, len(inputs), 6):
            for i in (n, n + 2):
                if (
                    sum(
                        x != y
                        for x, y in zip(inputs[i][0], inputs[i + 1][0], strict=True)
                    )
                    != 1
                ):
                    raise ValueError("Unmatched instruction")
        data, (idx, loc, ids) = batch(inputs, tok.pad_token_id, device)
        chunks.append((data, idx, loc, ids, torch.full_like(ids, space[0])))
    return chunks


def metrics(x):
    import torch

    if len(x) % 6:
        raise ValueError("Expected complete stopping groups")
    a, b, c, d, plain, readout = x.reshape(-1, 6, *x.shape[1:]).unbind(1)
    return torch.stack(((a + d) / 2, (b + c) / 2, plain, readout), 1)


def fit(dz, fixed=None):
    import torch

    jac = metrics(dz)
    if jac.shape[1:] != (4, DEPTH * HEADS) or not torch.isfinite(dz).all():
        raise ValueError("Invalid boundary Jacobian")
    expected = dz.new_tensor([1.0, -1.0, 1.0, 0.0])
    contrast = (jac * expected[:, None]).sum(1)
    sites = select(contrast.reshape(-1, DEPTH, HEADS)) if fixed is None else fixed
    edits = {}
    for arm in ("stop", "stoprandom", "stopearly"):
        group = sites["random" if arm == "stoprandom" else "selected"]
        by_layer(group)
        ids = [i * HEADS + h for i, h, _ in group]
        x = jac[:, :, ids].flatten(0, 1)
        goal = expected.abs() if arm == "stopearly" else expected
        y = goal.repeat(len(jac))
        gram = x.T @ x
        gram.diagonal().add_(DAMPING * gram.diagonal().mean())
        v = torch.linalg.solve(gram, x.T @ y)
        if not torch.isfinite(v).all() or v.norm() <= 1e-10:
            raise ValueError("No stopping direction")
        v = v * (RADIUS / v.norm())
        edits[arm] = [[i, h, float(f)] for (i, h, _), f in zip(group, v, strict=True)]
    edits["reverse"] = [[i, h, -x] for i, h, x in edits["stop"]]
    return sites, edits


def measure(engine, chunks):
    import torch

    return metrics(torch.cat([values(engine, b) for b in chunks]).cpu())


def meta(seed):
    return {
        "seed": seed,
        "source": read(LAB / initial(seed) / "export.json")["digest"],
        "fit": protocol("fit"),
        "replicate": protocol("replicate"),
        "damping": DAMPING,
        "radius": RADIUS,
    }


def run(seed):
    import torch

    info = meta(seed)
    engine, fp = load_checked(initial(seed))
    if fp != info["source"]:
        raise ValueError("Wrong source")
    engine.model.requires_grad_(False)
    _, dz = jacobian(engine, batches(engine.tok, "fit"))
    fixed = (
        None if seed == SEEDS[0] else read(ROOT / str(SEEDS[0]) / "scan.json")["sites"]
    )
    sites, edits = fit(dz, fixed)
    data = batches(engine.tok, "replicate")
    arms = {}
    with torch.no_grad():
        baseline = measure(engine, data)
        for key, edit in edits.items():
            factors = gains(edit, "cuda")
            predicted = metrics(dz @ (factors.cpu().double() - 1).flatten()).mean(0)
            with gated(layers_of(engine), factors):
                delta = measure(engine, data) - baseline
            if not torch.equal(baseline, measure(engine, data)):
                raise RuntimeError("Rollback changed baseline")
            arms[key] = {
                "edit": edit,
                "predicted": predicted.tolist(),
                "delta": delta.tolist(),
            }
            print(key, arms[key]["predicted"], delta.mean(0).tolist(), flush=True)
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Parameters changed")
    write(
        ROOT / str(seed) / "scan.json",
        {"meta": info, "sites": sites, "baseline": baseline.tolist(), "arms": arms},
    )


def job(seed):
    from campaign import Work

    deps = [ROOT / initial(seed) / "complete.json"]
    if seed != SEEDS[0]:
        deps.append(ROOT / str(SEEDS[0]) / "scan.json")
    return Work(
        f"stop-map-{seed}",
        ROOT / str(seed) / "scan.json",
        ("./torch-run", "stop_map.py", str(seed)),
        tuple(deps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
