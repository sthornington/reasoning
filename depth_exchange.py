"""Localize the use of a step count, then test repeated computation at fixed size."""

import argparse
from contextlib import contextmanager

from core_fit import layers_of
from host_snapshot import fingerprint
from inquiry import write
from loop_trial import GAIN, SPAN, STARTS, layout, verify_cache
from relay_depth import SPLIT, done
from relay_edit import logits
from relay_study import DIRECT, ROOT, check, collect, panel, path, protocol, source
from route_transfer import load_checked
from skills_probe import LAB
from transfer import encode
from width_study import SEEDS, read

ARMS = ("repeat", "full", "boost")
CHUNK = 18


def directory(seed):
    return ROOT / str(seed) / "visits"


def name(seed, start, mode):
    if start not in STARTS or mode not in ARMS:
        raise ValueError("Unsupported visit plan")
    return f"visits_{seed}_{start}_{mode}"


def info(seed):
    return {
        "model": read(LAB / source(seed) / "export.json")["digest"],
        "seed": seed,
        "starts": list(STARTS),
        "span": SPAN,
        "gain": GAIN,
        "prompts": {k: protocol(k) for k in ("depth_map", "depth_rep", SPLIT)},
    }


def batches(tok, split, device="cuda"):
    import torch

    if split not in ("depth_map", "depth_rep"):
        raise ValueError("No selection or tuning on the test panels")
    data = [
        encode(tok, {"system": DIRECT, "user": q.prompt, "gold": q.gold})
        for q in panel(split)
    ]
    if len(data) % CHUNK or any(len(y) != 2 for _, y in data):
        raise ValueError("Misaligned depth batches")
    for j in range(0, len(data), CHUNK):
        group = data[j : j + CHUNK]
        x = torch.tensor([item[0] for item in group], device=device)
        y = torch.tensor([item[1][0] for item in group], device=device)
        for kind in ("depth", "start"):
            for perm in permutations(kind):
                if not ((x != x[perm]).sum(1) == 1).all() or (y == y[perm]).any():
                    raise ValueError("Mismatched prompt or answer")
        yield x, y


def permutations(kind):
    if kind not in ("depth", "start"):
        raise ValueError("Unknown permutation")
    for shift in (1, 2):
        ids = []
        for i in range(CHUNK):
            base, off = divmod(i, 9)
            depth, start = divmod(off, 3)
            if kind == "depth":
                depth = (depth + shift) % 3
            else:
                start = (start + shift) % 3
            ids.append(base * 9 + depth * 3 + start)
        yield ids


@contextmanager
def move_update(blocks, start, donors, pos=-1):
    """Replace only the change accumulated in the window at one position."""
    stored = []

    def entering(module, args):
        stored.append(args[0][:, pos].float().clone())

    def leaving(module, args, h):
        (first,) = stored
        delta = h[:, pos].float() - first
        updated = h.clone()
        updated[:, pos] = (first + delta[donors]).to(h.dtype)
        return updated

    a = blocks[start].register_forward_pre_hook(entering)
    try:
        b = blocks[start + SPAN - 1].register_forward_hook(leaving)
        try:
            yield
        finally:
            b.remove()
    finally:
        a.remove()


def measure(engine, split):
    import torch

    blocks = layers_of(engine)
    result = {str(i): {k: [] for k in ("depth", "start")} for i in STARTS}
    with torch.inference_mode():
        for x, y in batches(engine.tok, split):
            idx = torch.arange(len(y), device=x.device)
            clean = logits(engine, x)
            for i in STARTS:
                for kind in ("depth", "start"):
                    effects = []
                    for perm in permutations(kind):
                        with move_update(blocks, i, perm):
                            z = logits(engine, x)
                        delta = clean - z
                        effect = delta[idx, y] - delta[idx, y[perm]]
                        if not torch.isfinite(effect).all():
                            raise ValueError("Nonfinite depth response")
                        effects.append(effect.reshape(-1, 9).mean(1))
                    result[str(i)][kind].extend(torch.stack(effects).mean(0).tolist())
            with move_update(blocks, STARTS[0], next(permutations("depth")), pos=0):
                early = logits(engine, x)
            if not early.equal(clean) or not logits(engine, x).equal(clean):
                raise RuntimeError("Unexpected prefix effect or hook left in place")
            print(split, len(result[str(STARTS[0])]["depth"]), flush=True)
    return result


def selected(discovery):
    from statistics import mean

    return max(STARTS, key=lambda i: mean(discovery[str(i)]["depth"]))


def checked(seed):
    data = read(directory(seed) / "scan.json")
    choice = (
        selected(data["discovery"]) if seed == SEEDS[0] else checked(SEEDS[0])["window"]
    )
    if data["info"] != info(seed) or data["window"] != choice:
        raise ValueError("Depth scan mismatch")
    return data


def run(seed):
    import torch

    engine, fp = load_checked(source(seed))
    settings = info(seed)
    if fp != settings["model"]:
        raise ValueError("Incorrect depth student")
    folder = directory(seed)
    if (folder / "scan.json").is_file():
        checked(seed)
    else:
        discovery = measure(engine, "depth_map")
        choice = (
            selected(discovery) if seed == SEEDS[0] else checked(SEEDS[0])["window"]
        )
        replication = measure(engine, "depth_rep")
        if fingerprint(engine.model) != fp:
            raise RuntimeError("Weight change in depth scan")
        write(
            folder / "scan.json",
            {
                "info": settings,
                "window": choice,
                "discovery": discovery,
                "replication": replication,
            },
        )
    check(read(path(source(seed), SPLIT, "direct")), fp, SPLIT, "direct")
    x, _ = next(batches(engine.tok, "depth_rep"))
    with torch.inference_mode():
        reference = logits(engine, x)
    for start in STARTS:
        for arm in ARMS:
            with layout(engine, start, arm):
                verify_cache(engine)
                collect(engine, name(seed, start, arm), fp, SPLIT, "direct")
            with torch.inference_mode():
                if not logits(engine, x).equal(reference):
                    raise RuntimeError("Repeated layout did not roll back")
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Changed weights in depth trial")
    write(folder / "complete.json", settings)


def job(seed):
    from campaign import Work

    deps = (done(source(seed)),)
    if seed != SEEDS[0]:
        deps += (directory(SEEDS[0]) / "scan.json",)
    return Work(
        f"depth-visits-{seed}",
        directory(seed) / "complete.json",
        ("./torch-run", "depth_exchange.py", str(seed)),
        deps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
