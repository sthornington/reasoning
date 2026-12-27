"""Preserve responses along tool-input directions in an early route edit."""

import argparse
import asyncio
import subprocess
from contextlib import contextmanager

import condition_study as tools
from condition_map import prepare
from depth_fit import FINAL, label, marker, verify
from host_snapshot import fingerprint
from inquiry import write
from policy_public import MODES
from policy_public import label as public
from relay_edit import logits
from relay_study import ROOT, collect, protocol
from research_trial import OUT, Remote, assess, serve_engine
from route_transfer import load_checked, projections, transplant
from skills_probe import digest
from width_study import SEEDS, read

SEED = SEEDS[0]
RANK = 32
RANDOM = 184371
ARMS = {
    "protect": "Tool inputs",
    "random": "Random subspace",
    "scale": "Matched shrinkage",
}
BASE = ROOT / "protected-route"


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown intervention")
    return "protectroute_" + str(SEED) + "_" + arm


def done(arm):
    return BASE / arm / "complete.json"


def spec(arm):
    refs = {k: verify(SEED, k) for k in ("base", "weak")}
    if (
        any(read(marker(SEED, k)) != m for k, m in refs.items())
        or refs["base"]["model"] != refs["weak"]["spec"]["source"]
    ):
        raise ValueError("Mismatched reference exports")
    start = refs["weak"]["spec"]["start"]
    return {
        "arm": arm,
        "rank": RANK,
        "random": RANDOM,
        "inputs": digest(refs),
        "sources": {k: r["model"] for k, r in refs.items()},
        "layers": list(range(start, start + refs["weak"]["spec"]["span"])),
        "directory": {k: tools.protocol(k) for k in ("fit", "replicate", "test")},
        "routes": protocol(FINAL),
        "snapshots": {k: read(OUT / "teacher" / f"{k}.json")["digest"] for k in MODES},
    }


def basis(x, rank):
    import torch

    h = x.detach().cpu().double()
    if rank <= 0 or rank > min(h.shape):
        raise ValueError("Unsupported protected rank")
    values, u = torch.linalg.eigh(h @ h.T)
    if values[-rank] <= 1e-10 * values[-1] or not torch.isfinite(values).all():
        raise ValueError("Degenerate calibration")
    q = (h.T @ u[:, -rank:]) / values[-rank:].sqrt()
    if (q.T @ q - torch.eye(rank)).abs().max() > 1e-5:
        raise ValueError("Nonorthogonal basis")
    return q.to(device=x.device, dtype=torch.float32)


def modify(before, after, q, control, arm):
    if arm not in ARMS or q.shape != control.shape:
        raise ValueError("Unmatched projection")
    d = after.float() - before.float()
    if d.norm() == 0:
        raise ValueError("Unchanged projection")
    # Remove the input component, not a component of the output vocabulary.
    protected = d - (d @ q) @ q.T
    if arm == "random":
        update = d - (d @ control) @ control.T
    elif arm == "scale":
        update = d * (protected.norm() / d.norm())
    else:
        update = protected
    return (before.float() + update).to(after.dtype)


def capture(engine, pairs, indices, split):
    import torch

    if split not in ("fit", "replicate"):
        raise ValueError("No calibration on evaluation states")
    cache = {i: [] for i in indices}
    handles = []
    try:
        for i in indices:

            def save(module, args, i=i):
                cache[i].append(args[0][:, -1].detach().float().clone())

            handles.append(pairs[i][0].register_forward_pre_hook(save))
        for x, _, pos, _ in prepare(engine.tok, split):
            if not (pos == x.shape[1] - 1).all():
                raise ValueError("Expected the last prompt position")
            logits(engine, x)
    finally:
        for h in handles:
            h.remove()
    result = {i: torch.cat(rows) for i, rows in cache.items()}
    if any(len(r) != len(tools.panel(split)) for r in result.values()):
        raise ValueError("Incomplete activation sample")
    return result


@contextmanager
def changed(source, target, indices, calibration, replication, arm):
    import torch

    saved = []
    results = []
    try:
        for i in indices:
            x = calibration[i]
            q = basis(x, RANK)
            g = torch.Generator(device="cpu").manual_seed(RANDOM + i)
            control = torch.linalg.qr(
                torch.randn(q.shape, generator=g), mode="reduced"
            ).Q.to(q.device)
            for old, new in zip(source[i], target[i], strict=True):
                a, b = old.weight.detach(), new.weight.detach()
                edit = modify(a, b, q, control, arm)
                d = b.float() - a.float()
                e = edit.float() - a.float()

                def ratio(h, d=d, e=e):
                    return float((h @ e.T).norm() / (h @ d.T).norm())

                results.append(
                    [float(e.norm() / d.norm()), ratio(x), ratio(replication[i])]
                )
                saved.append((new, new.weight))
                new.weight = torch.nn.Parameter(edit, requires_grad=False)
        yield results
    finally:
        for module, previous in saved:
            module.weight = previous


def worker(arm):
    import torch

    cfg = spec(arm)
    original, base_id = load_checked(label(SEED, "base"))
    engine, fit_id = load_checked(label(SEED, "weak"))
    if cfg["sources"] != {"base": base_id, "weak": fit_id}:
        raise ValueError("Wrong checkpoints")
    source, target = projections(original), projections(engine)
    layers = cfg["layers"]
    tools.evaluate(original, label(SEED, "base"), base_id, "test", "direct")
    tools.evaluate(engine, label(SEED, "weak"), fit_id, "test", "direct")
    with transplant(target, source, layers):
        if fingerprint(engine.model) != base_id:
            raise ValueError("Weights outside the selected projections changed")
    with torch.inference_mode():
        calibration = capture(original, source, layers, "fit")
        replication = capture(original, source, layers, "replicate")
        x = prepare(engine.tok, "replicate")[0][0]
        clean = logits(engine, x)
        with changed(source, target, layers, calibration, replication, arm) as ratios:
            identity = fingerprint(engine.model)
            if (
                identity in cfg["sources"].values()
                or not torch.isfinite(torch.tensor(ratios)).all()
            ):
                raise RuntimeError("Invalid update")
            model = name(arm)
            pinned = BASE / arm / "fingerprint.json"
            if pinned.exists() and read(pinned) != identity:
                raise ValueError("Different edit on resume")
            write(pinned, identity)
            collect(engine, model, identity, FINAL, "direct")
            tools.evaluate(engine, model, identity, "test", "direct")
            serve_engine(engine)
            if fingerprint(engine.model) != identity:
                raise RuntimeError("Modified trial model")
        if (
            not torch.equal(clean, logits(engine, x))
            or fingerprint(engine.model) != fit_id
            or fingerprint(original.model) != base_id
        ):
            raise RuntimeError("Failed rollback")
    write(
        BASE / arm / "weights.json", {"spec": cfg, "model": identity, "ratios": ratios}
    )


async def public_check(remote, arm, cfg):
    from mcp_client import connect

    async with connect() as call:
        await assess(
            remote, call, public(name(arm)), snapshot=cfg["snapshots"]["independent"]
        )


def run(arm):
    cfg = spec(arm)
    frozen = BASE / arm / "inputs.json"
    if frozen.exists() and read(frozen) != cfg:
        raise RuntimeError("Changed calibration")
    write(frozen, cfg)
    with subprocess.Popen(
        ["./torch-run", "route_protect.py", arm, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        remote = Remote(proc)
        if remote.receive() != "READY":
            raise RuntimeError("Offline model unavailable")
        try:
            asyncio.run(public_check(remote, arm, cfg))
        finally:
            remote.send("END")
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise RuntimeError("Weight experiment failed")
    record = read(BASE / arm / "weights.json")
    if record["spec"] != cfg:
        raise RuntimeError("Wrong experimental recipe")
    responses = {}
    for m, snapshot in cfg["snapshots"].items():
        data = read(OUT / public(name(arm)) / (m + ".json"))
        if data["digest"] != snapshot or [r["uid"] for r in data["rows"]] != [
            r["uid"] for r in read(OUT / "teacher" / (m + ".json"))["rows"]
        ]:
            raise RuntimeError("Different MCP evidence or queries")
        responses[m] = digest(data)
    write(done(arm), {"weights": digest(record), "public": responses})


def jobs():
    from campaign import Work

    for arm in ARMS:
        yield Work(
            "protect-route-" + arm,
            done(arm),
            (".local/research-tools/bin/python", "-u", "route_protect.py", arm),
            (
                marker(SEED, "base"),
                marker(SEED, "weak"),
                *(OUT / "teacher" / (m + ".json") for m in MODES),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    (worker if args.worker else run)(args.arm)
