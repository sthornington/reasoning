"""Rank packed groups in the deployed student using teacher-answer sensitivity."""

import random
from contextlib import contextmanager

import card_focus as focus
from binding_portable import checksum
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

n, base = focus.n, focus.base
b = n.b
SOURCE = focus.SOURCE
COUNT = b.KEEP
KEEP = 14
REMOVE = COUNT - KEEP
WIDTH = KEEP * b.BLOCK
ROOT = n.ROOT / "second-width"
DONE = ROOT / "built.json"
TIMING = ROOT / "cpu.json"
SEED = 153871
RAW = {"slim-response": "Answer sensitivity", "slim-power": "Input energy"}
REPAIR = {"slim-response-fit": "slim-response", "slim-power-fit": "slim-power"}
FILES = {**RAW, **{k: RAW[p] + ", refitted" for k, p in REPAIR.items()}}
TIMED = {SOURCE: "Before removal", **RAW}


def path(k):
    if k not in FILES:
        raise ValueError("Unknown width study")
    return b.o.t.FOLDER / (k + ".gguf")


def completed(k):
    return ROOT / (k + ".json") if k in REPAIR else DONE


def degrees(parent):
    groups = REMOVE * b.f.N * b.f.HIDDEN
    return {
        "parameters": parent["parameters"] - 3 * b.BLOCK * groups,
        "bytes": parent["bytes"] - groups * (2 * 144 + b.f.BLOCK_BYTES),
    }


def calibration():
    rules, tools = n.lessons()
    rng = random.Random(SEED)
    # Keep distinct records and keep all variants of a rule together.
    names = set(rng.sample(list(n.e.task.TOPICS), 8))
    group_ids = [int(q.uid.split("-")[1]) for q in n.depth_fit.panel(n.depth_fit.FIT)]
    if group_ids != [i // 9 for i in range(288)]:
        raise ValueError("Unmatched rule families")
    maps = set(rng.sample(range(16), 10))
    sets = []
    for choose, size in ((True, 72), (False, 36)):
        a = [row for i, row in enumerate(rules) if ((i // 18) in maps) == choose]
        t = [
            row
            for row in tools
            if (row["user"].split()[1].removesuffix(".") in names) == choose
        ]
        sets.append(rng.sample(a, size) + rng.sample(t, size))
    if len({x["user"] for group in sets for x in group}) != 216:
        raise ValueError("Overlapping records")
    return sets


def spec():
    p = n.checked(SOURCE)
    return {
        "version": 1,
        "parent": p["sha256"],
        **degrees(p),
        "seed": SEED,
        "width": WIDTH,
        "inputs": digest(calibration()),
        "probes": digest([base.questions(), [base.s.paired(k) for k in base.s.SPLITS]]),
    }


@contextmanager
def gates(layers, batch_size, valid, *, block=b.BLOCK, grams=None, width=b.WIDTH):
    import torch

    if block <= 0 or width % block or (grams is not None and len(grams) != len(layers)):
        raise ValueError("Invalid measurement dimensions")
    count = width // block
    params = []
    energy = []
    handles = []

    def attach(gate, idx):
        def hook(module, args):
            x = args[0]
            groups = x.reshape(batch_size, x.shape[1], count, block)
            if grams is not None:
                v = x.detach()[valid].float()
                grams[idx].addmm_(v.T, v)
            values = groups.detach().float().square().mean(-1)
            energy[idx] = (values * valid[:, :, None]).sum(1) / valid.sum(
                1, keepdim=True
            )
            return ((groups * gate.to(x)[:, None, :, None]).reshape_as(x),)

        return hook

    try:
        for i, layer in enumerate(layers):
            gate = torch.ones(
                batch_size, count, device=valid.device, requires_grad=True
            )
            params.append(gate)
            energy.append(None)
            handles.append(
                layer.mlp.down_proj.register_forward_pre_hook(attach(gate, i))
            )
        yield params, energy
    finally:
        for handle in handles:
            handle.remove()


def margins(logits, gold, rows, count):
    import torch

    target = logits.gather(1, gold[:, None]).flatten()
    others = logits.scatter(1, gold[:, None], -torch.inf).logsumexp(-1)
    lengths = torch.bincount(rows, minlength=count)
    return ((target - others) / lengths[rows]).sum()


def measure(engine, items, *, block=b.BLOCK, grams=None):
    import torch

    changes, powers = [], []
    for i in range(0, len(items), 12):
        examples = items[i : i + 12]
        batch = n.transfer.batch(examples, engine.tok.pad_token_id, "cuda")
        lengths = batch[0].new_tensor([len(x) + len(y) - 1 for x, y in examples])
        valid = (
            torch.arange(batch[0].shape[1], device=lengths.device)[None, :]
            < lengths[:, None]
        )
        with gates(
            base.core.layers_of(engine), len(examples), valid, block=block, grams=grams
        ) as (
            params,
            energy,
        ):
            logits, gold = n.forward(engine, batch)
            loss = margins(logits, gold, batch[1][0], len(examples))
            grads = torch.autograd.grad(loss, params)
            changes.append(torch.stack(grads, dim=1).detach())
            powers.append(torch.stack(energy, dim=1))
        print("Measured", i + len(examples), len(items), flush=True)
    return tuple(torch.cat(x).float().cpu().numpy() for x in (changes, powers))


def rank(train, check):
    import numpy as np

    if any(
        x.shape != (nobs, b.f.N, COUNT) or not np.isfinite(x).all()
        for (g, p), nobs in ((train, 144), (check, 72))
        for x in (g, p)
    ):
        raise ValueError("Bad response sample")
    records = []
    for layer in range(b.f.N):
        fit = train[0][:, layer, :].astype("float64")
        test = check[0][:, layer, :].astype("float64")
        q = fit.T @ fit / len(fit)
        choices = {
            "slim-response": b.choose(q, REMOVE, padded=False),
            "slim-power": sorted(
                map(
                    int,
                    np.argsort(train[1][:, layer, :].mean(0), kind="stable")[:REMOVE],
                )
            ),
        }
        rec = {}
        for k, ids in choices.items():
            rec[k] = {
                "drop": ids,
                "fit": float(np.mean(fit[:, ids].sum(1) ** 2)),
                "check": float(np.mean(test[:, ids].sum(1) ** 2)),
            }
        records.append(rec)
    return records


def gather(records, k, device):
    import torch

    return [
        torch.tensor(
            [j for j in range(b.WIDTH) if j // b.BLOCK not in rec[k]["drop"]],
            device=device,
        )
        for rec in records
    ]


def build():
    import torch

    cfg = spec()
    with focus.deployed() as (engine, g):
        parent = g.GGUFReader(str(n.path(SOURCE)))
        panels = base.batches(engine.tok)
        with torch.no_grad():
            raw = base.logits(engine, panels)
        data = [
            measure(engine, [n.transfer.encode(engine.tok, row) for row in group])
            for group in calibration()
        ]
        records = rank(*data)
        results = {}
        with torch.no_grad():
            base.check_equal(raw, base.logits(engine, panels))
            for k in RAW:
                sha = b.export(
                    g,
                    parent,
                    cfg,
                    records,
                    k,
                    count=COUNT,
                    keep=KEEP,
                    destination=path(k),
                )
                ids = gather(records, k, "cuda")
                slim = base.condensed(engine, base.decode(g, path(k), sha), ids)
                actual = base.trial(engine, panels, ids, slim)
                print(k, sha[:8], actual["match"], flush=True)
                if not actual["match"]["exact"]:
                    raise ValueError("Mask does not match the reduced model")
                results[k] = {"sha256": sha, **actual}
            baseline = base.measurements(raw, panels)
    data = {"records": records, "models": results, "base": baseline}
    write(DONE, {"spec": cfg, "data": data, "digest": digest(data)})


def repair_config(k):
    key = REPAIR[k]
    info = checked(key)
    return {
        **spec(),
        "parent": info["sha256"],
        "before": key,
        "teacher": digest(n.lessons()),
        "settings": n.SETTINGS,
    }


def repair(k):
    import torch

    cfg = repair_config(k)
    parent = REPAIR[k]
    with focus.deployed() as (engine, g):
        torch.manual_seed(n.SEED)
        full = base.core.remember(engine)
        try:
            with torch.no_grad():
                ids = gather(read(DONE)["data"]["records"], parent, "cuda")
                slim = base.condensed(
                    engine, base.decode(g, path(parent), cfg["parent"]), ids
                )
                base.core.restore(engine, slim)
                fp = fingerprint(engine.model)
                panels = base.batches(engine.tok)
                raw = base.logits(engine, panels)
                if (
                    base.measurements(raw, panels)
                    != read(DONE)["data"]["models"][parent]["physical"]
                ):
                    raise ValueError("Different start")
            modules = n.sites(engine)
            items = [
                n.transfer.encode(engine.tok, row)
                for group in n.lessons()
                for row in group
            ]
            values, losses = n.train(engine, modules, items, None)
            with torch.no_grad():
                base.check_equal(raw, base.logits(engine, panels))
                with n.apply(modules, values, activations=True):
                    active = base.logits(engine, panels)
                base.check_equal(raw, base.logits(engine, panels))
                decoded, meta = n.export(
                    g, cfg, k, modules, values, source=path(parent), destination=path(k)
                )
                with n.apply(modules, decoded):
                    actual = base.logits(engine, panels)
                base.check_equal(raw, base.logits(engine, panels))
                base.check_equal(active, actual)
                if (
                    fingerprint(engine.model) != fp
                    or checksum(path(parent)) != cfg["parent"]
                ):
                    raise ValueError("Invalid recovery")
                report = {
                    "meta": meta,
                    "losses": losses,
                    "physical": base.measurements(actual, panels),
                }
        finally:
            base.core.restore(engine, full)
    write(completed(k), {"spec": cfg, "data": report, "digest": digest(report)})


def checked(k):
    data = read(completed(k))
    cfg = repair_config(k) if k in REPAIR else spec()
    meta = read(path(k).with_suffix(".json"))
    if (
        data["spec"] != cfg
        or data["digest"] != digest(data["data"])
        or any(meta[key] != v for key, v in cfg.items())
        or meta["format"] != k
        or path(k).stat().st_size != cfg["bytes"]
    ):
        raise ValueError("Different reduced file")
    if k in REPAIR:
        if (
            data["data"]["meta"] != meta
            or len(data["data"]["losses"]) != n.SETTINGS["epochs"] * 24
            or meta["vectors"] != 52
        ):
            raise ValueError("Invalid gain refit")
    else:
        trial = data["data"]["models"][k]
        if (
            trial["sha256"] != meta["sha256"]
            or not trial["match"]["exact"]
            or meta["plan"] != digest(data["data"]["records"])
        ):
            raise ValueError("Wrong removal plan")
    return meta


def trials(k, built, parent):
    from campaign import Work

    for label, panel in (("rules", n.cmd.rules), ("records", n.h)):
        yield Work(
            k + "-" + label + "-direct",
            panel.marker(k, "direct"),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "block_trial.py",
                k,
                label,
                "direct",
            ),
            (
                built,
                panel.marker(parent, "direct"),
                panel.marker("teacher", "direct"),
            ),
        )


def jobs():
    from campaign import Work

    yield Work(
        "second-width-build",
        DONE,
        ("./torch-run", "second_width.py", "build"),
        (n.marker(SOURCE),),
    )
    for k in FILES:
        if k in REPAIR:
            yield Work(
                k + "-train",
                completed(k),
                ("./torch-run", "second_width.py", k),
                (DONE,),
            )
        yield from trials(k, completed(k), REPAIR.get(k, SOURCE))
    yield Work(
        "second-width-cpu",
        TIMING,
        ("env", "CUDA_VISIBLE_DEVICES=", "python3", "-u", "second_width.py", "cpu"),
        (DONE,),
    )


def timings(run=False):
    import residual_bench as bench

    cfg = bench.setup({k: n.e.rev.fingerprint(k) for k in TIMED})
    if run and not TIMING.is_file():
        bench.run_suite(cfg, TIMING, n.e.rev.student_file)
    return bench.checked(read(TIMING), cfg)


def timing_report():
    from followups import row

    if not TIMING.is_file():
        return []
    results = timings()
    lines = []
    for k, label in TIMED.items():
        runs = [r for r in results if r["file"] == k]
        lines.append(
            row(
                label,
                *(f"{r['peak']:,.1f}" for r in runs),
                *(f"{r['seconds']:.2f}" for r in runs),
            )
        )
    return [
        "### How much memory and time did the second reduction save?",
        "",
        "Use three GB10 CPU threads, one warmup and a single uncached prompt of the same length. Generate exactly sixteen tokens in each run and reverse file order for the second pass. Peak resident memory includes the server. These measurements apply to this machine.",
        "",
        "| File | First MiB | Second MiB | First seconds | Second seconds |",
        "|---|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def report():
    from statistics import mean

    from followups import row

    if not DONE.is_file():
        return []
    data = read(DONE)["data"]
    records = data["records"]
    shared = sum(
        len(set(r["slim-response"]["drop"]) & set(r["slim-power"]["drop"]))
        for r in records
    )
    predictions = [
        row(
            label,
            *(f"{mean(r[k][key] for r in records):.6f}" for key in ("fit", "check")),
        )
        for k, label in RAW.items()
    ]
    changes = []
    parent = n.checked(SOURCE)
    for k, label in {SOURCE: "Before removal", **FILES}.items():
        if k == SOURCE:
            meta, panels = parent, data["base"]
        else:
            if not completed(k).is_file():
                continue
            meta = checked(k)
            panels = (read(completed(k))["data"] if k in REPAIR else data["models"][k])[
                "physical"
            ]
        changes.append(
            row(
                label,
                f"{meta['parameters']:,}",
                f"{meta['bytes']:,}",
                meta.get("changed", "–") if k in REPAIR else "–",
                *(
                    sum(v[x] for v in panels.values())
                    for x in ("joint", "exact", "sets")
                ),
            )
        )
    return [
        "## Can answer sensitivity guide another width reduction?",
        "",
        f"The [second reduction](ACTIVATIONS.md#can-we-narrow-an-already-repaired-model) keeps {KEEP} of {COUNT} groups in each feed-forward layer. The two methods removed {shared} of the same {b.f.N * REMOVE} groups. We measured how each group affects the log odds of verified teacher replies. The table averages the predicted squared change for a single layer over 26 layers. Smaller predictions mean less local sensitivity. Both samples come from training, with different subjects and rule maps.",
        "",
        "| Selection | Fit /144 examples | Check /72 examples |",
        "|---|---:|---:|",
        *predictions,
        "",
        "Each reduced file reproduced the intervention on all 120 next-token distributions after decoding its weights. Undoing the interventions restored the starting distributions. For the refits, the only changes allowed are 72 updates to 52 existing scale vectors. Lookup requires the correct first tokens with and without the measurement. Sets require six correct rule tokens together. Full replies, games and tool calls are scored separately.",
        "",
        "| File | Parameters | Bytes | Scales changed by refit | Lookup /24 | Rules /72 | Sets /12 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *changes,
        "",
        *timing_report(),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("build", "cpu", *REPAIR))
    arg = parser.parse_args().key
    if arg == "cpu":
        timings(run=True)
    elif arg == "build":
        if not DONE.exists():
            build()
        for k in RAW:
            checked(k)
    else:
        if not completed(arg).exists():
            repair(arg)
        checked(arg)
