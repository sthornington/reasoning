"""Find exactly which physical feed-forward blocks differ between two deployed files."""

import argparse
import itertools
import math
import random

import bit_tensors
import card_order_fit
import writer_mask as m
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

q = m.q
t = q.t
b = t.b
N = b.KEEP
NEW = t.path(q.models(N)[0])


def plans():
    old = read(b.DONE)["records"]
    b.validate(old)
    return [x[m.lift.DONOR]["drop"] for x in old], t.checked(q.models(N)[0])["drop"]


def audit(gg, cfg):
    import numpy as np

    parent, old, new = m.lift.MODEL, m.BASE, NEW
    for loc, sha in zip(
        (parent, old, new),
        (cfg["mapping"]["parent"], cfg["model"], cfg["mapping"]["base"]),
        strict=True,
    ):
        if checksum(loc) != sha:
            raise ValueError("Wrong input file")
    wide, original, target = [gg.GGUFReader(str(x)) for x in (parent, old, new)]
    if bytes(original.data[: original.data_offset]) != bytes(
        target.data[: target.data_offset]
    ):
        raise ValueError("Different file headers")
    layers = {name: i for i in range(b.f.N) for name in b.f.o.names(i)}
    source = {v.name: v for v in wide.tensors}
    for cut, drops in zip((original, target), plans(), strict=True):
        if len(cut.tensors) != len(source) or {v.name for v in cut.tensors} != set(
            source
        ):
            raise ValueError("Wrong tensors")
        for v in cut.tensors:
            x = source[v.name]
            i = layers.get(v.name)
            expected = x.data if i is None else b.select_tensor(x, i, drops[i])
            if v.tensor_type != x.tensor_type or not np.array_equal(
                v.data.view("u1").reshape(-1), expected.view("u1").reshape(-1)
            ):
                raise ValueError(f"Incorrect reconstruction of {v.name}")
    return len(source), wide


NAMES = {
    "scan": "Larger student",
    "depth": "Depth",
    "quiet": "Quiet",
    "random": "Random",
}
SEED = 768043
ROOT = q.folder(N) / "host"
DONE = ROOT / "complete.json"


def choose(counts, effects, selected):
    size = len(selected)
    if (
        size != 4
        or selected != sorted(set(selected))
        or min(selected) < 0
        or max(selected) >= len(counts)
        or len(counts) != len(effects)
        or not all(math.isfinite(v) for v in effects)
        or not all(0 < v < N for v in counts)
    ):
        raise ValueError("Invalid activation sites")
    budget = sum(counts[i] for i in selected)
    choices = [
        ids
        for ids in itertools.combinations(
            sorted(set(range(len(counts))) - set(selected)), size
        )
        if sum(counts[j] for j in ids) == budget
    ]
    if len(choices) < 3:
        raise ValueError("Insufficient matched controls")
    depth = min(choices, key=lambda ids: abs(sum(ids) - sum(selected)))
    quiet = min(choices, key=lambda ids: sum(abs(effects[j]) for j in ids))
    if depth == quiet:
        raise ValueError("Duplicate control")
    pick = random.Random(SEED).choice([v for v in choices if v not in (depth, quiet)])
    return {
        "scan": selected,
        "depth": list(depth),
        "quiet": list(quiet),
        "random": list(pick),
    }


def arms():
    return [k + suffix for suffix in ("", "-out") for k in NAMES]


def layers(sites, arm, count=b.f.N):
    if arm not in arms():
        raise ValueError("Unknown layer mixture")
    s = sites[arm.split("-")[0]]
    return [i for i in range(count) if (i in s) != arm.endswith("-out")]


def files(arm):
    if arm not in arms():
        raise ValueError("Unknown host")
    return ROOT / (arm + ".gguf"), ROOT / (arm + "-adapter.gguf")


def config():
    cfg = m.config(N)
    mask = m.verify(N, read(m.marker(N)), cfg)["missing"]
    scan = card_order_fit.checked("intact")
    counts = [len(set(a) - set(z)) for a, z in zip(*plans(), strict=True)]
    if counts != list(map(len, mask["ids"])):
        raise ValueError("Channel maps differ")
    sites = choose(counts, scan["single"], scan["sites"]["strong"])
    return {
        "protocol": 1,
        "seed": SEED,
        "sites": sites,
        "source": digest(scan["single"]),
        "endpoint": cfg,
        "masked": mask["sha256"],
        "blocks": counts,
        "bytes": m.BASE.stat().st_size,
        "parameters": t.spec(N)["parameters"],
    }


def verify(doc, cfg):
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or set(data) != set(arms())
        or len(
            {v["model"] for v in data.values()}
            | {cfg["endpoint"]["model"], cfg["endpoint"]["mapping"]["base"]}
        )
        != len(data) + 2
    ):
        raise ValueError("Wrong mixtures")
    for arm, v in data.items():
        model, adapter = files(arm)
        if (
            v["layers"] != layers(cfg["sites"], arm)
            or model.stat().st_size != cfg["bytes"]
            or adapter.stat().st_size != cfg["endpoint"]["bytes"]
            or v["tensors"] != len(bit_tensors.native_names())
        ):
            raise ValueError("Wrong host deployment")
    return data


def prepare():
    import torch

    torch.set_num_threads(2)
    gg = bit_tensors.library()
    cfg = config()
    e = cfg["endpoint"]
    ROOT.mkdir(exist_ok=True, parents=True)
    tensors, wide = audit(gg, e)
    first, second = plans()

    def load(loc, sha):
        return m.lift.bridge.load_adapter(gg, loc, sha, b.WIDTH, "cpu")

    source = load(m.path(N, "missing"), cfg["masked"])
    target = load(q.path(N, "gather"), e["recipient"])

    def padded(factors, drop):
        return q.lora.padded(factors, [q.indices(x, N) for x in drop], m.lift.WIDTH)

    reference = padded(source, first)

    def check(factors, drop):
        if any(
            not torch.equal(x, y)
            for old, new in zip(reference, padded(factors, drop), strict=True)
            for x, y in zip(old, new, strict=True)
        ):
            raise ValueError("Adapter changed in parent coordinates")

    check(target, second)
    data = {}
    for arm in arms():
        use = layers(cfg["sites"], arm)
        model, adapter = files(arm)
        drops = [(first if i in use else second)[i] for i in range(b.f.N)]
        records = [{arm: {"drop": x}} for x in drops]
        sha = b.export(
            gg,
            wide,
            {"bytes": cfg["bytes"], "parameters": cfg["parameters"]},
            records,
            arm,
            destination=model,
        )
        factors = [(source if i in use else target)[i] for i in range(b.f.N)]
        q.lora.export(gg, adapter, factors)
        saved = checksum(adapter)
        check(load(adapter, saved), drops)
        data[arm] = {"model": sha, "adapter": saved, "layers": use, "tensors": tensors}
        print(arm, use, flush=True)
    if (
        checksum(NEW) != e["mapping"]["base"]
        or checksum(m.BASE) != e["model"]
        or checksum(m.lift.MODEL) != e["mapping"]["parent"]
    ):
        raise ValueError("Changed inputs")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, config())
    write(DONE, doc)


def receipt(arm, mode, catalog):
    m.receipt(N, "missing", mode, catalog)
    return files(arm)[0].with_name(f"{arm}-{catalog}-{mode}.json")


def spec(n, arm, mode, catalog):
    if n != N:
        raise ValueError("Only same-width cuts can be exchanged")
    receipt(arm, mode, catalog)
    cfg = config()
    rec = verify(read(DONE), cfg)[arm]
    base = m.spec(N, "missing", mode, catalog)
    return {
        **base,
        "condition": arm,
        "layers": rec["layers"],
        "adapter": rec["adapter"],
        "model": rec["model"],
    }


def checked(arm, mode, catalog):
    return q.verify_trial(
        read(receipt(arm, mode, catalog)), spec(N, arm, mode, catalog), mode, catalog
    )


def mapping():
    from campaign import Work

    return Work(
        "writer-host",
        DONE,
        ("./torch-run", "writer_host.py"),
        (m.marker(N), card_order_fit.marker("intact")),
    )


def jobs(mode, catalog):
    from campaign import Work

    for arm in arms():
        yield Work(
            f"writer-host-{catalog}-{mode}-{arm}",
            receipt(arm, mode, catalog),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "writer_host.py",
                arm,
                mode,
                catalog,
            ),
            (DONE, m.receipt(N, "missing", mode, catalog)),
        )


def effects(old, new, restore, replace):
    lost = old - new
    return [
        len(lost),
        len(lost & restore),
        len(lost - replace),
        len((old & new) - restore),
        len((old & new) - replace),
        len(old) + len(new) - len(restore) - len(replace),
    ]


def report():
    if not DONE.exists():
        return []
    cfg = config()
    data = verify(read(DONE), cfg)
    lines = [
        "### Can four layers from the larger student predict which blocks to restore?",
        "",
        f"We [chose four layers](ACTIVATIONS.md#can-four-layers-from-the-larger-student-predict-which-blocks-to-restore) by exchanging evidence order in the 3.22B student. We restored the earlier cut's feed-forward tensors at those layers in the newer 2.69B file. We also ran the reverse substitution. Both start with the tool adapter restricted to the common channels. We checked all {data['scan']['tensors']} tensors against the same parent in both files. The serialized headers match. Every exported combination preserves the adapter in parent coordinates. Each has {cfg['parameters']:,} base parameters, {cfg['bytes']:,} model bytes and {cfg['endpoint']['bytes']:,} adapter bytes.",
        "",
        "| Selection | Layers | Blocks exchanged |",
        "|---|---|---:|",
        *(
            row(
                label,
                ", ".join(map(str, cfg["sites"][key])),
                sum(cfg["blocks"][j] for j in cfg["sites"][key]),
            )
            for key, label in NAMES.items()
        ),
        "",
    ]
    table = []
    paths = []
    for catalog, mode in (
        ("independent", "direct"),
        ("first", "direct"),
        ("independent", "deliberating"),
    ):
        seen = {
            k: checked(k, mode, catalog)
            for k in arms()
            if receipt(k, mode, catalog).exists()
        }
        if not seen:
            continue
        bench = m.g if catalog == "independent" else m.g.t
        field = "minimal" if catalog == "independent" else "tools"
        teacher = bench.checked("teacher", mode)[0][field]
        desc = (catalog.capitalize(), m.g.t.MODE[mode])
        old = m.checked(N, "missing", mode, catalog)
        new = q.checked(q.models(N)[0], "gather", mode, catalog)
        for label, (s, cost) in [
            ("Earlier", old),
            ("Newer", new),
            *(
                (
                    NAMES[k.split("-")[0]]
                    + (" replaced" if k.endswith("-out") else " restored"),
                    v,
                )
                for k, v in seen.items()
            ),
        ]:
            table.append(
                row(
                    *desc,
                    label,
                    len(s[field]),
                    *q.wret(teacher, s[field]),
                    len(s["pairs"]),
                    len(s["reading"]) if catalog == "independent" else s["read"],
                    len(s["correct"]) if catalog == "independent" else s["grounded"],
                    f"{sum(cost['buffers'].values()):,.1f}",
                    f"{cost['seconds']:.1f}",
                )
            )
        for k, title in NAMES.items():
            if k in seen and k + "-out" in seen:
                paths.append(
                    row(
                        *desc,
                        title,
                        *effects(
                            old[0][field],
                            new[0][field],
                            seen[k][0][field],
                            seen[k + "-out"][0][field],
                        ),
                    )
                )
    if table:
        lines += [
            "Strict counts complete searches. Kept and missed partition 120B successes with the same budget. Pairs require both directions of the comparison. MiB sums reported runtime buffers. Seconds cover the batched trial.",
            "",
            "| Catalog | Tokens | Model | Strict | Kept | Missed | Pairs | Read | Grounded | MiB | Seconds |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *table,
            "",
        ]
    if paths:
        lines += [
            "Lost counts searches solved only by the earlier endpoint out of the two. We count how many return when restoring the four layers and how many disappear when replacing them in the earlier endpoint. Shared losses count previously correct searches at both endpoints that fail in each mixture. Interaction is the sum of endpoint scores less the sum of mixture scores.",
            "",
            "| Catalog | Tokens | Selection | Lost | Recovered | Disappeared | Shared lost restoring | Shared lost replacing | Interaction |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
            *paths,
            "",
        ]
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", nargs="*")
    args = cli.parse_args()
    if args.trial:
        key, mode, catalog = args.trial
        q.run_trial(
            N, key, mode, catalog, receipt(key, mode, catalog), files(key), spec
        )
    else:
        prepare()
