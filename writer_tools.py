"""Transfer an existing rank-eight tool adapter between physical cuts of one parent."""

import argparse
import math
import random
from collections import Counter

import gate_trial as g
import lift_intact as lift
import writer_delta as d
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

w, t = d.w, d.t
lora = lift.p.s.d
SOURCE = "lift-mapped"
POSITIONAL = lift.SOURCES[0]
LABELS = {
    "gather": "Gather surviving channels",
    "shift": "Shift one block",
    "index": "Keep old indices",
}


def arms(n):
    t.marker(n)
    return list(LABELS)[: 3 if n == 24 else 2]


def models(n):
    return [w.pg.base(n), d.keys(n)[0]]


def folder(n):
    return t.marker(n).parent / f"writer-tools-{n}"


def marker(n):
    return folder(n) / "mapped.json"


def path(n, arm):
    if arm not in arms(n):
        raise ValueError("Unknown adapter")
    return lift.p.path(POSITIONAL) if arm == "index" else folder(n) / (arm + ".gguf")


def config(n):
    parent = t.checked(w.pg.base(n))
    origin = lift.config()
    if parent["parent"] != origin["model"] or parent["width"] != n * t.b.BLOCK:
        raise ValueError("Mismatched parent")
    return {
        "version": 1,
        "parent": parent["parent"],
        "base": parent["sha256"],
        "width": parent["width"],
        "lifted": lift.checked()[SOURCE]["sha256"],
        "prior": origin["adapters"][POSITIONAL],
        "map": digest(parent["drop"]),
        "params": (parent["width"] + t.b.f.HIDDEN) * t.b.f.N * lora.RANK,
    }


def indices(dropped, n):
    import torch

    if (
        len(dropped) != t.b.COUNT - n
        or sorted(set(dropped)) != dropped
        or min(dropped) < 0
        or max(dropped) >= t.b.COUNT
    ):
        raise ValueError("Invalid channel map")
    return (
        torch.arange(lift.WIDTH)
        .view(t.b.COUNT, t.b.BLOCK)[[i for i in range(t.b.COUNT) if i not in dropped]]
        .flatten()
    )


def gather(source, ids, shift=0):
    return [
        (a[:, idx.roll(shift)].contiguous(), b)
        for (a, b), idx in zip(source, ids, strict=True)
    ]


def validate_projection(source, actual, ids, shift=0):
    import torch

    rng = torch.Generator().manual_seed(771013)
    for (wide, output), (a, b), idx in zip(source, actual, ids, strict=True):
        use = idx.roll(shift)
        if (
            len(idx.unique()) != len(idx)
            or not torch.equal(wide[:, use], a)
            or not torch.equal(output, b)
        ):
            raise ValueError("Different transferred adapter")
        x = torch.randn(len(idx), 4, dtype=torch.float64, generator=rng)
        y = x.new_zeros(wide.shape[1], 4)
        y[use] = x
        if not torch.allclose(
            output.double() @ (wide.double() @ y),
            b.double() @ (a.double() @ x),
            atol=1e-9,
            rtol=1e-9,
        ):
            raise ValueError("Different adapter response")


def verify(n, doc, cfg):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data) != set(arms(n))
        or len({v["sha256"] for v in data.values()}) != len(data)
        or len({v["bytes"] for v in data.values()}) != 1
    ):
        raise ValueError("Unmatched tool adapter")
    for arm, info in data.items():
        if (
            info["bytes"] != path(n, arm).stat().st_size
            or info["bytes"] <= 2 * cfg["params"]
        ):
            raise ValueError("Wrong adapter size")
        if arm == "index" and info["sha256"] != cfg["prior"]:
            raise ValueError("Changed positional control")
    return data


def prepare(n):
    import torch

    import bit_tensors

    torch.set_num_threads(2)
    cfg = config(n)
    folder(n).mkdir(parents=True, exist_ok=True)
    gguf = bit_tensors.library()
    source = lift.bridge.load_adapter(
        gguf, lift.path(SOURCE), cfg["lifted"], lift.WIDTH, "cpu"
    )
    ids = [indices(drop, n) for drop in t.checked(w.pg.base(n))["drop"]]
    if len(ids) != t.b.f.N:
        raise ValueError("Missing layers")
    data = {}
    for arm in arms(n):
        file = path(n, arm)
        if arm != "index":
            shift = 0 if arm == "gather" else t.b.BLOCK
            factors = gather(source, ids, shift)
            if not file.exists():
                lora.export(gguf, file, factors)
            reloaded = lift.bridge.load_adapter(
                gguf, file, checksum(file), cfg["width"], "cpu"
            )
            validate_projection(source, reloaded, ids, shift)
        data[arm] = {"sha256": checksum(file), "bytes": file.stat().st_size}
    if checksum(t.path(w.pg.base(n))) != cfg["base"] or config(n) != cfg:
        raise ValueError("Changed inputs")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(n, doc, cfg)
    write(marker(n), doc)
    print(n, cfg["params"], data["gather"]["bytes"], flush=True)


def receipt(k, arm, mode, catalog):
    n, _ = t.role(k)
    if (
        k not in models(n)
        or arm not in arms(n)
        or mode not in g.t.MODE
        or catalog not in ("independent", "first")
    ):
        raise ValueError("Unplanned combination")
    return folder(n) / k / arm / f"{catalog}-{mode}.json"


def spec(k, arm, mode, catalog):
    receipt(k, arm, mode, catalog)
    n, _ = t.role(k)
    meta = verify(n, read(marker(n)), config(n))[arm]
    parent = g.spec(k, mode) if catalog == "independent" else g.t.spec(k, mode)
    if parent["model"] != t.checked(k)["sha256"]:
        raise ValueError("Changed recipient")
    return {
        **parent,
        "catalog": catalog,
        "key": k,
        "mapping": arm,
        "adapter": meta["sha256"],
        "extra_bytes": meta["bytes"],
    }


def score(rows, mode, catalog):
    if catalog == "independent":
        return g.score(rows, mode)
    task = g.t.task
    return task.score(rows, mode, read(task.x.h.SNAPSHOT))


def checked(k, arm, mode, catalog):
    doc = read(receipt(k, arm, mode, catalog))
    return verify_trial(doc, spec(k, arm, mode, catalog), mode, catalog)


def verify_trial(doc, cfg, mode, catalog):
    data = doc["data"]
    cost = data["cost"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(cost["buffers"]) != {"model", "compute", "KV", "adapter"}
        or not all(0 < v < 1e6 for v in cost["buffers"].values())
        or not 0 < cost["seconds"] < math.inf
    ):
        raise ValueError("Changed tool evaluation")
    return score(data["rows"], mode, catalog), cost


def run(k, arm, mode, catalog):
    n, _ = t.role(k)
    dest = receipt(k, arm, mode, catalog)
    run_trial(k, arm, mode, catalog, dest, (t.path(k), path(n, arm)), spec)


def run_trial(k, arm, mode, catalog, dest, files, describe):
    cfg = describe(k, arm, mode, catalog)
    rows, cost = g.t.trial.adapter(
        k,
        mode,
        config=lambda *_: cfg,
        path=lambda *_: dest,
        evaluator=g.evaluate if catalog == "independent" else g.t.task.evaluate,
        files=files,
    )
    expected = score(rows, mode, catalog)
    data = {"rows": rows, "cost": cost}
    if describe(k, arm, mode, catalog) != cfg:
        raise ValueError("Changed inputs")
    write(dest, {"config": cfg, "data": data, "digest": digest(data)})
    if verify_trial(read(dest), cfg, mode, catalog) != (expected, cost):
        raise ValueError("Changed tool scoring")
    print(
        k,
        arm,
        mode,
        catalog,
        len(expected["minimal" if catalog == "independent" else "tools"]),
        flush=True,
    )


def mapping(n):
    from campaign import Work

    return Work(
        f"writer-adapter-{n}",
        marker(n),
        ("./torch-run", "writer_tools.py", "prepare", str(n)),
        (lift.DONE, t.marker(n)),
    )


def jobs(n, mode, catalog):
    from campaign import Work

    bench = g if catalog == "independent" else g.t
    for k in models(n):
        for arm in arms(n):
            dest = receipt(k, arm, mode, catalog)
            deps = [marker(n), t.receipt(k), bench.marker(k, mode), g.h.x.h.SNAPSHOT]
            if mode != "direct":
                deps.append(receipt(k, arm, "direct", catalog))
            yield Work(
                f"writer-tool-{catalog}-{mode}-{k}-{arm}",
                dest,
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "writer_tools.py",
                    "run",
                    k,
                    arm,
                    mode,
                    catalog,
                ),
                tuple(deps),
            )


def contrast(control, aligned, teacher, topics):
    """Resample complete exhibits including both goals and every evidence condition."""
    counts = Counter(x[0] for x in aligned)
    counts.subtract(x[0] for x in control)
    if not topics or not set(counts) <= set(topics) or len(set(topics)) != len(topics):
        raise ValueError("Unmatched topics")
    effects = [counts[k] for k in topics]
    rng = random.Random(79814)
    boot = sorted(sum(rng.choices(effects, k=len(effects))) for _ in range(5000))
    return [
        len(aligned - control),
        len(control - aligned),
        len((aligned - control) & teacher),
        len((control - aligned) & teacher),
        sum(v > 0 for v in effects),
        sum(v < 0 for v in effects),
        f"{boot[124]:+d} to {boot[4874]:+d}",
    ]


def report():
    lines = [
        "### Can a compressed writer reuse the tool adapter through the channel map?",
        "",
        "We [transferred a rank-eight adapter](ACTIVATIONS.md#can-a-compressed-writer-reuse-the-tool-adapter-through-the-channel-map) using the channel identities of the common parent. Compare restoring the surviving columns, shifting whole blocks of those columns and reusing the old indices at equal width. Each test launches the student with that adapter. Unassisted answers use the unmodified model file in separate runs. These measurements cannot establish live switching.",
        "",
    ]
    for catalog in ("independent", "first"):
        bench = g if catalog == "independent" else g.t
        rows, comparisons = [], []
        for mode, budget in g.t.MODE.items():
            if catalog == "first" and mode != "direct":
                continue
            if catalog == "independent" and not g.marker("teacher", mode).exists():
                continue
            if catalog == "first" and not g.t.task.marker("teacher", mode).exists():
                continue
            ref = bench.checked("teacher", mode)[0]
            field = "minimal" if catalog == "independent" else "tools"
            for n in t.WIDTHS:
                for k in models(n):
                    ready = [
                        arm
                        for arm in arms(n)
                        if receipt(k, arm, mode, catalog).exists()
                    ]
                    if not ready:
                        continue
                    results = {}
                    for arm in [None, *ready]:
                        if arm:
                            stats, cost = checked(k, arm, mode, catalog)
                        else:
                            stats, cost = bench.checked(k, mode)
                        tasks = stats[field]
                        results[arm] = tasks
                        rows.append(
                            row(
                                t.FILES[k],
                                budget,
                                LABELS[arm] if arm else "Off",
                                len(tasks),
                                *wret(ref[field], tasks),
                                len(stats["pairs"]),
                                len(stats["reading"])
                                if catalog == "independent"
                                else stats["read"],
                                len(stats["correct"])
                                if catalog == "independent"
                                else stats["grounded"],
                                f"{path(n, arm).stat().st_size:,}" if arm else 0,
                                f"{sum(cost['buffers'].values()):,.1f}",
                                f"{cost['seconds']:.1f}",
                            )
                        )
                    if catalog == "independent" and "gather" in results:
                        for arm, tasks in results.items():
                            if arm != "gather":
                                comparisons.append(
                                    row(
                                        t.FILES[k],
                                        budget,
                                        LABELS[arm] if arm else "Off",
                                        *contrast(
                                            tasks,
                                            results["gather"],
                                            ref[field],
                                            g.book.TOPICS,
                                        ),
                                    )
                                )
        if rows:
            lines += [
                f"{catalog.capitalize()} catalog. Kept and lost count strict successes of the 120B reference with the same token budget per turn. Pairs require both inequalities. Grounded allows extra calls.",
                "",
                "| Model | Budget | Adapter | Strict | Kept | Lost | Pairs | Reading | Grounded | Extra bytes | GPU MiB | Seconds |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        if comparisons:
            lines += [
                "Compared with each control, count the exact strict searches gained and lost by the mapped adapter and the subset that the 120B reference solved. Better and worse count the twelve exhibits by sign of their net change. The exploratory 95% interval for the total net change resamples whole exhibits, keeping both goals and all evidence conditions together.",
                "",
                "| Model | Budget | Control | Gained | Lost | Teacher gained | Teacher lost | Better | Worse | 95% interval |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
                *comparisons,
                "",
            ]
    return (
        lines
        if len(lines) > 4
        else lines + ["The first tool trials with the mapped adapter are pending.", ""]
    )


def wret(ref, student):
    return len(ref & student), len(ref - student)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").add_argument("n", choices=t.WIDTHS, type=int)
    runner = sub.add_parser("run")
    for name in ("key", "arm", "mode", "catalog"):
        runner.add_argument(name)
    args = cli.parse_args()
    if args.cmd == "run":
        run(args.key, args.arm, args.mode, args.catalog)
    else:
        prepare(args.n)
