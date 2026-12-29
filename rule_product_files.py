"""Restore selected packed layers and measure the budget after offsetting their cost."""

import math
from contextlib import contextmanager
from statistics import mean

import rule_product_map as q
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

p, anchor, narrow, m, cut, core = q.p, q.anchor, q.narrow, q.m, q.cut, q.core
ROOT = narrow.ROOT / "product"
DONE = ROOT / "copy.json"
INPUTS = ROOT / "digits.json"
PARENT = "shield"
ARMS = ("product-high", "product-low", "grow-high", "grow-low")
TOKEN_PIN = "2259cbdd1af0f35b1c53d5d4ba132275d97c558a515efe3ab01ef8a2dad37fdf"


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown copy")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def job():
    from campaign import Work

    return Work(
        "rule-product-copy",
        DONE,
        ("./torch-run", "rule_product_files.py"),
        (narrow.DONE, anchor.DONE, q.ex.INPUTS),
    )


def config():
    return {
        "version": 1,
        "shield": narrow.checked()["files"][PARENT]["sha256"],
        "cut": narrow.config(),
        "seed": q.SEED,
        "material": q.fingerprint(),
        "inputs": TOKEN_PIN,
    }


def groups(name, sites, costs, original):
    selected = sites[name.split("-")[1]]
    reductions = (
        {i: d for i, d, *_ in costs[:12]} if name.startswith("product-") else {}
    )
    if set(reductions) & set(selected):
        raise ValueError("Conflicting changes")
    plans = []
    columns = {}
    for i, missing in enumerate(original):
        if i in selected:
            drop = []
        else:
            survivors = [k for k in range(cut.COUNT) if k not in missing]
            extra = reductions.get(i, [])
            drop = sorted([*missing, *(survivors[j] for j in extra)])
            if extra:
                columns[i] = [j for j in range(cut.KEEP) if j not in extra]
        plans.append({name: {"drop": drop}})
    sizes = [cut.COUNT - len(r[name]["drop"]) for r in plans]
    if (
        sum(sizes) != cut.KEEP * 26 + (36 if name.startswith("grow-") else 0)
        or sizes.count(33) != 4
    ):
        raise ValueError("Wrong packed capacity")
    return plans, sizes, columns


def cost(base, sizes):
    extra = sum(sizes) - cut.KEEP * 26
    return {
        "bytes": base["bytes"] + extra * (cut.BYTES // 234),
        "parameters": base["parameters"] + extra * (cut.SAVED // 234),
    }


def factors(weights, original, sizes, columns):
    import torch

    result = []
    for i, size in enumerate(sizes):
        if size == cut.COUNT:
            a, b = original[i]
        else:
            a, b = weights[i]
            if i in columns:
                a = a.reshape(len(a), cut.KEEP, cut.BLOCK)[:, columns[i]].reshape(
                    len(a), -1
                )
        if a.shape != (4 if size == cut.COUNT else 64, size * cut.BLOCK) or b.shape != (
            m.HIDDEN,
            len(a),
        ):
            raise ValueError("Bad factor widths")
        # Original gains are two. A shared alpha of eight requires B times
        # sixteen for the rank-64 sites and leaves rank four unchanged.
        stored = b * (len(a) // 4)
        if not torch.equal(stored * (4 / len(a)), b):
            raise ValueError("Factor rounding")
        result.append((a, stored))
    return result


@contextmanager
def apply(engine, book, params, sites=q.LAYERS):
    before = core.remember(engine)
    try:
        for i, layer in enumerate(core.layers_of(engine)):
            tensors = tuple(
                m.base.tensors.decode(book[key], "cuda") for key in cut.f.o.names(i)
            )
            core.assign(layer, tensors)
        with q.fit.attach(engine, sites, params):
            yield
    finally:
        core.restore(engine, before)


def publish(gg, source, engine, base, name, sites, costs, weights, original, batches):
    plans, sizes, columns = groups(name, sites, costs, narrow.layout())
    info = cost(base, sizes)
    sha = cut.export(gg, source, info, plans, name, keep=sizes, destination=model(name))
    book = m.base.decode(gg, model(name), sha)
    params = factors(weights, original, sizes, columns)
    saved = q.fit.down_lora.export(gg, path(name), params, layers=q.LAYERS, alpha=8)
    loaded = [(a, b * (4 / len(a))) for a, b in saved]
    if any(
        not a.equal(x) or not b.equal(y)
        for (a, b), (x, y) in zip(
            loaded, [(a, b * (4 / len(a))) for a, b in params], strict=True
        )
    ):
        raise ValueError("Reload changed factors")
    record = {
        "model": sha,
        "sha256": checksum(path(name)),
        "widths": [size * cut.BLOCK for size in sizes],
        "bytes": model(name).stat().st_size + path(name).stat().st_size,
        "adapter": path(name).stat().st_size,
        "parameters": info["parameters"]
        + sum(v.numel() for pair in saved for v in pair),
    }
    with apply(engine, book, loaded):
        record["tests"] = scores(engine, batches)
    print("Verified layer copy", name, record["bytes"], flush=True)
    return record


def scores(engine, batches):
    return {
        k: q.summary(q.forward(engine, batch), batch) for k, batch in batches.items()
    }


def study(engine, gg, book, cut_book, base):
    raw = {k: q.inputs(engine.tok, k) for k in q.SPLITS}
    if digest(raw) != TOKEN_PIN:
        raise ValueError("Unexpected operand encoding")
    write(INPUTS, raw)
    batches = {k: q.pack(engine, v) for k, v in raw.items()}
    tool = q.pack(engine, [(row, [2]) for row in q.lessons()])
    weights = p.c.parent(gg)
    original = dict(
        zip(anchor.SITES, p.c.rank.original(gg, "cuda", "during"), strict=True)
    )
    matrices = core.remember(engine)
    with q.fit.attach(engine, anchor.SITES, list(original.values())):
        during = scores(engine, batches)
    surveys = {}
    with narrow.narrower(engine, cut_book), q.fit.attach(engine, q.LAYERS, weights):
        discovery, xs = q.survey(
            engine, batches["discovery"], (matrices, original), q.CANDIDATES
        )
        surveys["discovery"] = discovery
        sites = q.winners(
            {int(k): mean(q.contrast(v)) for k, v in discovery["sites"].items()}
        )
        selected = sorted(sites["high"] + sites["low"])
        _, _, tools = q.captures(engine, tool)
        costs = q.allocations(engine, weights, xs, tools, selected)
        print(
            "Selected",
            sites,
            "compensating layers",
            [r[0] for r in costs[:12]],
            flush=True,
        )
        for key in q.SPLITS[1:]:
            surveys[key] = q.survey(
                engine, batches[key], (matrices, original), selected
            )[0]
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    source = gg.GGUFReader(str(src))
    if set(book) != {v.name for v in source.tensors}:
        raise ValueError("Wrong base")
    files = {
        k: publish(
            gg, source, engine, base, k, sites, costs, weights, original, batches
        )
        for k in ARMS
    }
    with narrow.narrower(engine, cut_book), q.fit.attach(engine, q.LAYERS, weights):
        if scores(engine, batches) != {k: v["baseline"] for k, v in surveys.items()}:
            raise ValueError("Shield did not restore")
    with q.fit.attach(engine, anchor.SITES, list(original.values())):
        if during != scores(engine, batches):
            raise ValueError("During did not restore")
    return {
        "surveys": surveys,
        "during": during,
        "sites": sites,
        "costs": costs,
        "files": files,
    }


def validate(data, base):
    def check_result(values):
        margins, ok = values
        if (
            len(margins) != 2 * q.N
            or len(ok) != 2 * q.N
            or not all(math.isfinite(x) for x in margins)
            or not all(x in (0, 1) for x in ok)
        ):
            raise ValueError("Incomplete paired result")

    sites = data["sites"]
    surveys = data["surveys"]
    if set(surveys) != set(q.SPLITS) or set(data["during"]) != set(q.SPLITS):
        raise ValueError("Incomplete splits")
    if (
        q.winners(
            {
                int(k): mean(q.contrast(v))
                for k, v in surveys["discovery"]["sites"].items()
            }
        )
        != sites
    ):
        raise ValueError("Changed selection")
    active = set(sites["high"] + sites["low"])
    for split, s in surveys.items():
        check_result(data["during"][split])
        check_result(s["baseline"])
        if set(map(int, s["sites"])) != (
            set(q.CANDIDATES) if split == "discovery" else active
        ):
            raise ValueError("Missing intervention")
        for own, other in s["sites"].values():
            check_result(own)
            check_result(other)
    costs = data["costs"]
    if (
        len(costs) != 18
        or {r[0] for r in costs} != set(q.LAYERS) - active
        or costs != sorted(costs, key=lambda r: (r[2] + r[3], r[0]))
    ):
        raise ValueError("Incomplete layer allocation")
    for _, drop, x, y in costs:
        if (
            len(drop) != 3
            or drop != sorted(set(drop))
            or not 0 <= min(drop) <= max(drop) < 24
            or not (0 <= x < math.inf and 0 <= y < math.inf)
        ):
            raise ValueError("Wrong compensation")
    files = data["files"]
    if (
        set(files) != set(ARMS)
        or len({v["model"] for v in files.values()}) != 4
        or len({v["sha256"] for v in files.values()}) != 4
    ):
        raise ValueError("Missing control")
    original = narrow.layout()
    for name, record in files.items():
        _, sizes, _ = groups(name, sites, costs, original)
        expected = cost(base, sizes)
        adapters = sum(
            (4 if n == 33 else 64) * (n * cut.BLOCK + m.HIDDEN) for n in sizes
        )
        if (
            record["widths"] != [n * cut.BLOCK for n in sizes]
            or record["parameters"] != expected["parameters"] + adapters
            or not 0 < record["adapter"] - 2 * adapters < 65536
            or not 0 < record["bytes"] - record["adapter"] - expected["bytes"] < 256
        ):
            raise ValueError("Unexpected physical dimensions")
        if set(record["tests"]) != set(q.SPLITS):
            raise ValueError("Missing deployed split")
        for v in record["tests"].values():
            check_result(v)
    for a, b in (ARMS[:2], ARMS[2:]):
        if any(files[a][k] != files[b][k] for k in ("bytes", "adapter", "parameters")):
            raise ValueError("Unmatched storage")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed product audit")
    validate(data, doc["config"]["cut"])
    for name, v in data["files"].items():
        if (
            model(name).stat().st_size + path(name).stat().st_size != v["bytes"]
            or path(name).stat().st_size != v["adapter"]
        ):
            raise ValueError("Changed file size")
    return data


def checked(file=None):
    data = records(file)
    for name, v in data["files"].items():
        if checksum(model(name)) != v["model"] or checksum(path(name)) != v["sha256"]:
            raise ValueError("Changed copied weights")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = m.base.tensors.library()
    src, _ = m.layer_trial.file_info(anchor.MODEL)
    book = m.base.decode(gg, src, cfg["cut"]["parent"])
    small = narrow.verify_cut(gg, book, cfg["cut"])
    engine, _ = m.load_deployed(gg, book)
    before = m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, book, small, cfg["cut"])
    if (
        cfg != config()
        or before != m.base.fingerprint(engine.model)
        or checksum(src) != cfg["cut"]["parent"]
        or checksum(narrow.MODEL) != cfg["cut"]["base"]
    ):
        raise ValueError("Failed restoration")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified product transfers", flush=True)


if __name__ == "__main__":
    run()
