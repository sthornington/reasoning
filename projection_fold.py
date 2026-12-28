"""Fold discarded FFN channels into dense down projections at a fixed smaller width."""

import random

import channel_deploy as d
import function_order as f
import held_rules as rules
import lookup_trial as lookup
import quick_reasoning as quick
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

x, base = f.x, f.base
WIDTH = 2048
RANK = 64
SEED = 312671
SOURCE = f.SOURCE
ROOT = x.ROOT / "projection"
DONE = ROOT / "files.json"
FILES = {
    "fold-protect": "Protect both blocks",
    "fold-reply": "Answer sensitivity",
    "fold-random": "Matched replacement",
    "fold-low": "Protect, rank 64",
}


FITS = {"fold-fit-" + k.removeprefix("fold-"): k for k in FILES if k != "fold-low"}


def path(key):
    if key.startswith("name-"):
        import renamed_paths

        return renamed_paths.path(key)
    if key not in FILES and key not in FITS:
        raise ValueError("Unknown reduction")
    return d.b.o.t.FOLDER / (key + ".gguf")


def budget(info):
    count = f.N * d.b.f.HIDDEN * ((f.WIDTH - WIDTH) // f.BLOCK)
    return {
        "bytes": info["bytes"] - count * (2 * 144 + d.b.f.BLOCK_BYTES),
        "parameters": info["parameters"] - 3 * f.BLOCK * count,
    }


def select(order, width=WIDTH, block=f.BLOCK):
    rng = random.Random(SEED)
    plans = {k: [] for k in FILES}
    for row in order:
        n = len(row)
        if not 0 < 2 * block <= width < n or sorted(row) != list(range(n)):
            raise ValueError("Invalid selection")
        plain = list(range(width))
        chosen = set(row[: 2 * block])
        rest = [i for i in plain if i not in chosen]
        protected = sorted(chosen.union(rest[: width - len(chosen)]))
        count = sum(i >= width for i in protected)
        removed = set(rng.sample(plain, count))
        control = sorted(
            (set(plain) - removed).union(rng.sample(range(width, n), count))
        )
        plans["fold-reply"].append(plain)
        plans["fold-protect"].append(protected)
        plans["fold-low"].append(protected)
        plans["fold-random"].append(control)
    return plans


def spec():
    info = x.checked(SOURCE)
    return {
        "parent": info["sha256"],
        "version": 1,
        **budget(info),
        "selection": read(f.DONE)["digest"],
        "rank": RANK,
        "seed": SEED,
        "ridge": d.rank.RIDGE,
        "calibration": digest(d.s.calibration()),
        "width": WIDTH,
        "library": checksum(d.b.f.o.LIB),
    }


def project(delta, fit, check, rank):
    import torch

    if (
        not 0 < rank < min(len(fit), delta.shape[0])
        or fit.shape[1] != delta.shape[1]
        or not len(check)
    ):
        raise ValueError("Invalid projection sample")
    y = delta @ fit.T
    # The smaller Gram matrix has one row per calibration reply.
    _, v = torch.linalg.eigh(y.T @ y)
    q, _ = torch.linalg.qr(y @ v[:, -rank:], mode="reduced")
    low = q @ (q.T @ delta)
    val = delta @ check.T
    den = val.square().sum()
    if not torch.isfinite(low).all() or den <= 0:
        raise ValueError("Invalid solution")
    return low, float((q.T @ val).square().sum() / den)


def inputs(engine):
    import torch

    grams = [torch.zeros(f.WIDTH, f.WIDTH, device="cuda") for _ in range(f.N)]
    examples = []
    for split, rows in enumerate(d.s.calibration()):
        states = [[] for _ in grams]
        for start in range(0, len(rows), 12):
            items = [
                x.n.transfer.encode(engine.tok, r) for r in rows[start : start + 12]
            ]
            tokens, _ = x.n.transfer.batch(items, engine.tok.pad_token_id, "cuda")
            ends = tokens.new_tensor([len(a) - 1 for a, b in items])
            lengths = tokens.new_tensor([len(a) + len(b) - 1 for a, b in items])
            valid = (
                torch.arange(tokens.shape[1], device=tokens.device)[None, :]
                < lengths[:, None]
            )
            idx = torch.arange(len(items), device=tokens.device)

            def capture(i, states=states, idx=idx, ends=ends, split=split, valid=valid):
                def hook(m, args):
                    z = args[0].detach()
                    states[i].append(z[idx, ends].float())
                    if split == 0:
                        value = z[valid].float()
                        grams[i].addmm_(value.T, value)

                return hook

            handles = []
            try:
                for i, l in enumerate(base.core.layers_of(engine)):
                    handles.append(
                        l.mlp.down_proj.register_forward_pre_hook(capture(i))
                    )
                base.core.backbone_of(engine)(input_ids=tokens, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
        examples.append([torch.cat(v) for v in states])
    return grams, *examples


def correction(key, original, ids, grams, train, test):
    outputs = []
    energy = []
    for i, ((gate, up, down), keep) in enumerate(zip(original, ids, strict=True)):
        recovered = base.core.recover(down, grams[i], keep, d.rank.RIDGE)
        if key == "fold-low":
            retained = down.index_select(1, keep).float()
            low, fraction = project(
                recovered.float() - retained, train[i][:, keep], test[i][:, keep], RANK
            )
            energy.append(fraction)
            recovered = (retained + low).to(down)
        outputs.append((gate[keep], up[keep], recovered))
    return outputs, energy


def build():
    import torch

    cfg = spec()
    plans = select(f.checked()["order"])
    result = {}
    with f.deployed() as (engine, g, panels, raw):
        parent = g.GGUFReader(str(x.path(SOURCE)))
        original = base.core.remember(engine)
        calibration = inputs(engine)
        base.check_equal(raw, base.logits(engine, panels))
        for k, order in plans.items():
            ids = torch.tensor(order, device="cuda")
            direct = d.project(original, [None] * f.N, ids, False)
            cut = base.trial(engine, panels, ids, direct)
            if not cut["match"]["exact"]:
                raise ValueError("Physical reduction disagrees with activation mask")
            del direct
            repaired, energy = correction(k, original, ids, *calibration)
            trial = d.rank.run_at(engine, panels, original, raw, repaired)
            sha, loaded = d.write_compact(
                g, parent, cfg, path(k), ids, repaired, f.WIDTH, WIDTH
            )
            after = d.rank.run_at(engine, panels, original, raw, loaded)
            result[k] = {
                "order": digest(order),
                "replaced": sum(i >= WIDTH for row in order for i in row),
                "sha256": sha,
                "energy": energy,
                "cut": cut["physical"],
                "corrected": trial["scores"],
                "encoded": after["scores"],
            }
            del repaired, loaded
            print(k, result[k]["encoded"], flush=True)
    write(DONE, {"spec": cfg, "data": result, "digest": digest(result)})
    checked()


def checked(key=None):
    if key is not None and key.startswith("name-"):
        import renamed_paths

        return renamed_paths.checked(key)
    if key in FITS:
        import projection_fit

        return projection_fit.checked(key)
    rec = read(DONE)
    data, cfg = rec["data"], spec()
    if rec["spec"] != cfg or rec["digest"] != digest(data) or set(data) != set(FILES):
        raise ValueError("Changed compression")
    for k, order in select(f.checked()["order"]).items():
        item = data[k]
        if (
            item["order"] != digest(order)
            or path(k).stat().st_size != cfg["bytes"]
            or item["replaced"] != sum(i >= WIDTH for row in order for i in row)
            or len(item["energy"]) != (f.N if k == "fold-low" else 0)
            or any(not 0 <= v <= 1.0001 for v in item["energy"])
        ):
            raise ValueError("Unverified projection")
    return data if key is None else data[key]


async def evaluate(engine, mode, items=None):
    if mode != quick.MODE or items is not None:
        raise ValueError("Wrong evaluation")
    return {
        "logic": await quick.evaluate(engine, mode),
        "rules": await rules.evaluate(engine, mode),
        "tools": await lookup.evaluate(engine, mode),
    }


def marker(k):
    path(k)
    return ROOT / k / "trials.json"


def protocol(k):
    mode = quick.MODE
    return {
        "file": checked(k)["sha256"],
        "parent": quick.spec(SOURCE),
        "rule": rules.config(SOURCE, mode),
        "tools": lookup.spec(SOURCE, mode),
    }


def replay(k):
    rec = read(marker(k))
    data = rec["data"]
    if (
        rec["spec"] != protocol(k)
        or rec["digest"] != digest(data)
        or set(rec["resources"]["buffers"]) != {"compute", "model", "KV"}
        or not 0 < rec["resources"]["seconds"] < 1e5
    ):
        raise ValueError("Unverified deployment")
    return (
        quick.score(data["logic"]),
        rules.score(data["rules"], quick.MODE),
        lookup.score(data["tools"], read(x.h.SNAPSHOT), quick.MODE),
    )


def deploy(k):
    cfg = protocol(k)
    data, resources = x.e.run_student(
        k, quick.MODE, marker(k).parent, evaluate_panel=evaluate
    )
    write(
        marker(k),
        {"spec": cfg, "data": data, "digest": digest(data), "resources": resources},
    )
    replay(k)


def jobs():
    from campaign import Work

    yield Work(
        "projection-fold",
        DONE,
        ("./torch-run", "projection_fold.py", "build"),
        (f.DONE,),
    )
    yield from trials(FILES, DONE)


def trials(keys, done):
    from campaign import Work

    for k in keys:
        yield Work(
            "trial-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "projection_fold.py",
                k,
            ),
            (
                done,
                lookup.marker(SOURCE, quick.MODE),
                rules.marker(SOURCE, quick.MODE),
                quick.marker(SOURCE),
            ),
        )


def report():
    from statistics import mean

    from down_lora import tools_won
    from followups import row

    if not DONE.exists():
        return []
    data = checked()
    ref = {
        k: (
            quick.checked(k),
            rules.checked(k, quick.MODE),
            lookup.checked(k, quick.MODE),
        )
        for k in (SOURCE, "teacher")
    }
    rows, stages = [], []
    parent_costs = [
        read(v)["resources"]
        for v in (
            quick.marker(SOURCE),
            rules.marker(SOURCE, quick.MODE),
            lookup.marker(SOURCE, quick.MODE),
        )
    ]
    if any(c["buffers"] != parent_costs[0]["buffers"] for c in parent_costs):
        raise ValueError("Different parent runtime allocations")
    resources = [
        row(
            "2.08B before",
            f"{sum(parent_costs[0]['buffers'].values()):,.1f}",
            f"{sum(v['seconds'] for v in parent_costs):.1f}",
        )
    ]
    by_task = []
    labels = {SOURCE: "2.08B before", "teacher": "120B short", **FILES}
    labels.update({k: FILES[v] + ", refit" for k, v in FITS.items()})
    for key, name in labels.items():
        if key in FILES:
            r = data[key]
            stages.append(
                row(
                    name,
                    r["replaced"],
                    *(
                        sum(s[t] for s in r[p].values())
                        for p in ("cut", "corrected", "encoded")
                        for t in ("joint", "exact", "sets")
                    ),
                )
            )
        if key in FILES or key in FITS:
            if not marker(key).exists():
                continue
            a, b, c = replay(key)
            cost = read(marker(key))["resources"]
            resources.append(
                row(
                    name,
                    f"{sum(cost['buffers'].values()):,.1f}",
                    f"{cost['seconds']:.1f}",
                )
            )
        else:
            a, b, c = ref[key]
        old = ref[SOURCE]
        t = ref["teacher"]
        won = tools_won(c)
        by_task.append(
            row(
                name,
                *(
                    len(a["groups"][tag])
                    for tag in (
                        "balance",
                        "order",
                        "grid",
                        "evidence",
                        "logic",
                        "riddle",
                        "rule",
                    )
                ),
                len(old[0]["pairs"] - a["pairs"]),
                len(a["pairs"] - old[0]["pairs"]),
            )
        )
        rows.append(
            row(
                name,
                len(a["pairs"]),
                len(t[0]["pairs"] - a["pairs"]),
                len(a["games"]),
                len(b[2]),
                len(old[1][2] - b[2]),
                len(won),
                len(tools_won(old[2]) - won),
                len(won - tools_won(old[2])),
                len(tools_won(t[2]) - won),
                len(c["reading"]["wins"]),
            )
        )
    lines = [
        "## Can we fold the two protected blocks into a smaller file?",
        "",
        f"Each [1.71B export](ACTIVATIONS.md#can-the-two-blocks-guide-a-larger-physical-reduction) contains 1,711,438,848 parameters and occupies 1,063,762,848 bytes. Replaced counts changes in membership relative to keeping the first 2,048 channels of each layer. The rank-64 projection retained {mean(data['fold-low']['energy']):.1%} of the full repair's response energy on separate calibration examples, averaging the fractions across layers.",
        "",
        "Compare lookup pairs out of 24, rule tokens out of 72 and complete sets out of twelve after direct removal, output repair and actual encoding. Activation masks matched physical cuts before repair. These probes only check the first token.",
        "",
        "| File | Replaced | Cut pairs | Rules | Sets | Repair pairs | Rules | Sets | Encoded pairs | Rules | Sets |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stages,
        "",
        "The deployed runtime gets 24 tokens per reply. Refit rows use [24 additional updates](ACTIVATIONS.md#can-a-post-compression-scale-fit-rescue-complete-decisions) on the same 52 normalization vectors in each smaller file. Compare lost unaided pairs and lookup trials against the short-budget teacher. Lost and Added otherwise refer to the 2.08B parent. Reading supplies both sources.",
        "",
        "| File | Pairs /112 | Teacher lost | Games /24 | Maps /16 | Lost | Lookup /72 | Lost | Added | Teacher lost | Reading /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each unaided column requires both answers in a pair, out of 16. The last two columns compare the identities of all 112 pairs with the starting student.",
        "",
        "| File | Balance | Order | Grid | Evidence | Logic | Riddle | Rule | Lost | Added |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *by_task,
        "",
    ]
    if resources:
        lines.extend(
            [
                "These batched generation times cover the three panels. Buffers sum model, KV cache and compute allocations. The earlier reference used a fresh server for each panel, while each new file ran all panels together. Timing excludes loading and varies with the replies.",
                "",
                "| File | GPU buffers MiB | Seconds |",
                "|---|---:|---:|",
                *resources,
                "",
            ]
        )
    return lines


if __name__ == "__main__":
    import argparse

    import renamed_paths

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("build", *FILES, *FITS, *renamed_paths.FILES))
    key = parser.parse_args().key
    if key == "build":
        build()
    else:
        deploy(key)
