"""Isolate loss of adapter inputs from a change of the network supplying them."""

import argparse
import math
import random

import writer_tools as q
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

g, lift = q.g, q.lift
ARMS = {
    "missing": "Missing channels",
    "matched": "Norm control",
    "random": "Random control",
}
SEED = 768039
SOURCE = q.POSITIONAL
BASE = lift.cut.path(lift.DONOR)


def marker(n):
    return q.folder(n) / "input-loss" / "complete.json"


def path(n, arm):
    if arm not in ARMS:
        raise ValueError("Unknown mask")
    return marker(n).with_name(arm + ".gguf")


def config(n):
    cfg = q.config(n)
    mapped = q.verify(n, read(q.marker(n)), cfg)["gather"]
    return {
        "protocol": 1,
        "seed": SEED,
        "mapping": cfg,
        "recipient": mapped["sha256"],
        "model": lift.config()["donor"],
        "bytes": lift.p.path(SOURCE).stat().st_size,
    }


def masks(values, missing, rng):
    """Minimize overlap, then sorted absolute log distances, in that order."""
    if (
        sorted(set(missing)) != missing
        or not missing
        or len(missing) >= len(values)
        or min(missing) < 0
        or max(missing) >= len(values)
        or not all(0 <= x < math.inf for x in values)
    ):
        raise ValueError("Invalid missing inputs")
    logs = [math.log(max(x, 1e-30)) for x in values]
    target = sorted(logs[j] for j in missing)
    states = {0: (0, 0.0, ())}
    for i in sorted(range(len(values)), key=logs.__getitem__):
        for j in range(min(len(target), len(states)), 0, -1):
            overlap, cost, ids = states[j - 1]
            trial = (
                overlap + int(i in missing),
                cost + abs(logs[i] - target[j - 1]),
                (*ids, i),
            )
            states[j] = min(trial, states.get(j, trial))
    overlap, _, chosen = states[len(target)]
    if overlap != max(0, 2 * len(target) - len(values)):
        raise ValueError("Unexpected overlap")
    spare = [i for i in range(len(values)) if i not in missing]
    controls = rng.sample(spare, len(target) - overlap) + rng.sample(missing, overlap)
    return {"missing": missing, "matched": sorted(chosen), "random": sorted(controls)}


def energy(a, b, block):
    """One squared Frobenius norm per input block before the common LoRA multiplier."""
    a, b = a.double(), b.double()
    return (a * ((b.T @ b) @ a)).sum(0).view(-1, block).sum(1).clamp_min(0)


def mask(a, ids, block):
    x = a.clone()
    x.view(len(a), -1, block)[:, ids] = 0
    return x


def check_branch(old, output, changed, ids, block, gen):
    import torch

    new, b = changed
    if not torch.equal(b, output) or not torch.equal(new, mask(old, ids, block)):
        raise ValueError("Unrelated adapter weights changed")
    x = torch.randn(5, old.shape[1], generator=gen, dtype=torch.float64)
    altered = x.clone()
    altered.view(len(x), -1, block)[:, ids] = 0
    ref = (altered @ old.double().T) @ output.double().T
    pred = (x @ new.double().T) @ b.double().T
    if not torch.allclose(ref, pred, rtol=1e-9, atol=1e-9):
        raise ValueError("Different effect of masking input activations")


def verify(n, doc, cfg):
    data = doc["data"]
    if doc["config"] != cfg or doc["digest"] != digest(data) or set(data) != set(ARMS):
        raise ValueError("Changed mask study")
    if (
        len({v["sha256"] for v in data.values()} | {cfg["mapping"]["prior"]})
        != len(ARMS) + 1
    ):
        raise ValueError("Duplicated file")
    for arm, v in data.items():
        if (
            path(n, arm).stat().st_size != cfg["bytes"]
            or len(v["ids"]) != lift.cut.f.N
            or not 0 < v["energy"] < 1
            or not 0 <= v["log_gap"] < math.inf
        ):
            raise ValueError("Wrong file size or effect")
        for gone, chosen in zip(data["missing"]["ids"], v["ids"], strict=True):
            if (
                not 0 < len(gone) == len(chosen) < lift.cut.KEEP
                or chosen != sorted(set(chosen))
                or min(chosen) < 0
                or max(chosen) >= lift.cut.KEEP
                or (
                    arm != "missing"
                    and len(set(gone) & set(chosen))
                    != max(0, 2 * len(gone) - lift.cut.KEEP)
                )
            ):
                raise ValueError("Unmatched control")
    return data


def prepare(n):
    import torch

    import bit_tensors

    cfg = config(n)
    torch.set_num_threads(2)
    marker(n).parent.mkdir(parents=True, exist_ok=True)
    gguf = bit_tensors.library()
    if checksum(BASE) != cfg["model"]:
        raise ValueError("Changed original cut")
    load = lift.bridge.load_adapter
    donor = load(
        gguf, lift.p.path(SOURCE), cfg["mapping"]["prior"], lift.cut.WIDTH, "cpu"
    )
    gathered = load(
        gguf, q.path(n, "gather"), cfg["recipient"], cfg["mapping"]["width"], "cpu"
    )
    block = lift.cut.BLOCK
    rng = random.Random(SEED)
    gen = torch.Generator().manual_seed(SEED)
    book = []
    energies = []
    old_ids = [lift.indices(i) for i in range(len(donor))]
    fresh_ids = [q.indices(drop, n) for drop in q.t.checked(q.models(n)[0])["drop"]]
    for old, new, (a, b) in zip(old_ids, fresh_ids, donor, strict=True):
        shared = torch.isin(old[::block], new[::block])
        missing = (~shared).nonzero().flatten().tolist()
        vals = energy(a, b, block)
        book.append(masks(vals.sqrt().tolist(), missing, rng))
        energies.append(vals)
    reference = q.lora.padded(gathered, fresh_ids, lift.WIDTH)
    data = {}
    for arm in ARMS:
        ids = [v[arm] for v in book]
        factors = [
            (mask(a, remove, block), b)
            for (a, b), remove in zip(donor, ids, strict=True)
        ]
        file = path(n, arm)
        if not file.exists():
            q.lora.export(gguf, file, factors)
        sha = checksum(file)
        saved = load(gguf, file, sha, lift.cut.WIDTH, "cpu")
        for (a, b), new, remove in zip(donor, saved, ids, strict=True):
            check_branch(a, b, new, remove, block, gen)
        if arm == "missing":
            expanded = q.lora.padded(saved, old_ids, lift.WIDTH)
            if any(
                not torch.equal(x, y)
                for pair, ref in zip(expanded, reference, strict=True)
                for x, y in zip(pair, ref, strict=True)
            ):
                raise ValueError("Mapped adapter differs in parent coordinates")
        gaps = []
        for vals, removed in zip(energies, book, strict=True):
            x = vals.sqrt().clamp_min(1e-30).log()
            gaps.extend(
                (x[removed["missing"]].sort().values - x[removed[arm]].sort().values)
                .abs()
                .tolist()
            )
        data[arm] = {
            "sha256": sha,
            "ids": ids,
            "log_gap": sum(gaps) / len(gaps),
            "energy": float(
                sum(v[i].sum() for v, i in zip(energies, ids, strict=True))
                / sum(v.sum() for v in energies)
            ),
        }
        print(arm, len(gaps), data[arm]["energy"], data[arm]["log_gap"], flush=True)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, doc, config(n))
    write(marker(n), doc)


def receipt(n, arm, mode, catalog):
    if (catalog, mode) not in (
        ("first", "direct"),
        ("independent", "direct"),
        ("independent", "deliberating"),
    ):
        raise ValueError("Unknown test")
    return path(n, arm).with_name(f"{arm}-{catalog}-{mode}.json")


def spec(n, arm, mode, catalog):
    receipt(n, arm, mode, catalog)
    cfg = config(n)
    data = verify(n, read(marker(n)), cfg)
    bench = g if catalog == "independent" else g.t
    old = bench.spec(SOURCE, mode)
    if old["model"] != cfg["model"] or old["adapter"] != cfg["mapping"]["prior"]:
        raise ValueError("Different donor")
    return {
        **old,
        "catalog": catalog,
        "width": n,
        "condition": arm,
        "mask": digest(data[arm]["ids"]),
        "adapter": data[arm]["sha256"],
    }


def checked(n, arm, mode, catalog):
    doc = read(receipt(n, arm, mode, catalog))
    return q.verify_trial(doc, spec(n, arm, mode, catalog), mode, catalog)


def mapping(n):
    from campaign import Work

    return Work(
        f"writer-mask-{n}",
        marker(n),
        ("./torch-run", "writer_mask.py", str(n)),
        (q.marker(n),),
    )


def jobs(n, mode, catalog):
    from campaign import Work

    bench = g if catalog == "independent" else g.t
    requires = (
        marker(n),
        bench.marker(SOURCE, mode),
        q.receipt(q.models(n)[0], "gather", mode, catalog),
    )
    for arm in ARMS:
        yield Work(
            f"writer-mask-{n}-{catalog}-{mode}-{arm}",
            receipt(n, arm, mode, catalog),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "writer_mask.py",
                str(n),
                arm,
                mode,
                catalog,
            ),
            requires,
        )


def decompose(source, intermediate, target):
    lost = source - target
    return [
        len(lost),
        len(lost - intermediate),
        len(lost & intermediate),
        len((source & target) - intermediate),
        len((target - source) & intermediate),
        len(target - source - intermediate),
    ]


def report():
    diagnostics, table, traces = [], [], []
    for n, label in q.t.WIDTHS.items():
        if not marker(n).exists():
            continue
        data = verify(n, read(marker(n)), config(n))
        for arm, title in ARMS.items():
            v = data[arm]
            count = sum(len(x) for x in v["ids"])
            same = sum(
                len(set(a) & set(b))
                for a, b in zip(v["ids"], data["missing"]["ids"], strict=True)
            )
            diagnostics.append(
                row(
                    label,
                    title,
                    count,
                    same,
                    f"{100 * v['energy']:.4f}%",
                    f"{v['log_gap']:.4f}",
                )
            )
        for catalog, mode in (
            ("independent", "direct"),
            ("first", "direct"),
            ("independent", "deliberating"),
        ):
            ready = [arm for arm in ARMS if receipt(n, arm, mode, catalog).exists()]
            if not ready:
                continue
            bench = g if catalog == "independent" else g.t
            orig = bench.checked(SOURCE, mode)
            host = q.checked(q.models(n)[0], "gather", mode, catalog)
            field = "minimal" if catalog == "independent" else "tools"
            teacher = bench.checked("teacher", mode)[0][field]
            desc = (label, catalog.capitalize(), g.t.MODE[mode])
            for title, (stats, cost) in [
                ("Original", orig),
                *((ARMS[a], checked(n, a, mode, catalog)) for a in ready),
                ("New cut", host),
            ]:
                a = stats[field]
                table.append(
                    row(
                        *desc,
                        title,
                        len(a),
                        *q.wret(teacher, a),
                        len(stats["pairs"]),
                        len(stats["reading"])
                        if catalog == "independent"
                        else stats["read"],
                        len(stats["correct"])
                        if catalog == "independent"
                        else stats["grounded"],
                        f"{sum(cost['buffers'].values()):,.1f}",
                        f"{cost['seconds']:.1f}",
                    )
                )
                if title == ARMS["missing"]:
                    traces.append(
                        row(*desc, *decompose(orig[0][field], a, host[0][field]))
                    )
    if not diagnostics:
        return []
    lines = [
        "### Is the tool loss caused by the missing adapter inputs?",
        "",
        "We [mask inputs to the original adapter](ACTIVATIONS.md#is-the-tool-loss-caused-by-the-missing-adapter-inputs) without changing the original network. The missing-channel mask and the new cut's mapped adapter have identical factors when expanded to parent coordinates. Controls remove the same number of blocks from each layer. Overlap counts shared removals. Energy measures the share of squared effective adapter weight removed. Gap averages the absolute difference in log block norms after matching. Zeroing columns saves no bytes.",
        "",
        "| Target width | Mask | Blocks | Overlap | Energy | Gap |",
        "|---|---|---:|---:|---:|---:|",
        *diagnostics,
        "",
    ]
    if table:
        lines += [
            "The first four conditions use the original 2.69B model. The new cut uses its own network with the surviving adapter columns. Kept and lost track exact 120B successes under the same policy. Pairs require both comparison directions.",
            "",
            "| Target | Catalog | Tokens | Condition | Strict | Kept | Lost | Pairs | Read | Grounded | GPU MiB | Seconds |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
        ]
    if traces:
        lines += [
            "Follow each originally correct search through the missing-channel mask and then the new cut. Early losses already fail with the mask. Later losses survive the mask and fail on the new cut. Recovered counts temporary losses restored on the new cut. New successes are divided by when they first appeared. Different orders of intervention can give different attributions.",
            "",
            "| Target | Catalog | Tokens | Original lost | Early | Later | Recovered | New at mask | New at cut |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *traces,
            "",
        ]
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=q.t.WIDTHS)
    cli.add_argument("trial", nargs="*")
    args = cli.parse_args()
    if not args.trial:
        prepare(args.n)
    else:
        arm, mode, catalog = args.trial
        q.run_trial(
            args.n,
            arm,
            mode,
            catalog,
            receipt(args.n, arm, mode, catalog),
            (BASE, path(args.n, arm)),
            spec,
        )
