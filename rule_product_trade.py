"""Export and audit single-layer changes selected by operand counterfactuals."""

import math

import rule_product_groups as g
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

q, f = g.q, g.f
narrow, cut, m = f.narrow, f.cut, f.m
ROOT = f.ROOT / "groups"
DONE = ROOT / "swap.json"
PARENT = f.PARENT
ARMS = g.ARMS
RANK = 64
CONTROLS = {
    "trade-high": (PARENT, "trade-low", "lose-high", "trim-only"),
    "trade-low": (PARENT, "lose-low", "trim-only"),
    "lose-high": (PARENT, "lose-low"),
    "lose-low": (PARENT,),
    "trim-only": (PARENT,),
}


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown group edit")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def job():
    from campaign import Work

    return Work(
        "rule-product-groups",
        DONE,
        ("./torch-run", "rule_product_trade.py"),
        (f.DONE, f.INPUTS),
    )


def config():
    return {
        "version": 1,
        "base": f.config(),
        "reference": read(f.DONE)["digest"],
        "site": g.SITE,
        "count": g.NUMBER,
        "rank": RANK,
        "arms": list(ARMS),
    }


def plan(name, selection):
    ids, columns = g.edit(name, selection)
    drops = narrow.layout()
    drops[g.SITE] = sorted(set(range(cut.COUNT)) - set(ids))
    sizes = [cut.COUNT - len(v) for v in drops]
    return [{name: {"drop": x}} for x in drops], sizes, columns


def remap(a, columns, block):
    import torch

    if a.shape[1] % block:
        raise ValueError("Unaligned adapter")
    groups = a.reshape(len(a), -1, block)
    zero = torch.zeros_like(groups[:, 0])
    return torch.cat([zero if i is None else groups[:, i] for i in columns], dim=1)


def publish(gg, src, engine, base, weights, batches, name, selection):
    return publish_layout(
        gg,
        src,
        engine,
        base,
        weights,
        name,
        plan(name, selection),
        model(name),
        path(name),
        lambda: f.scores(engine, batches),
    )


def publish_layout(
    gg, src, engine, base, weights, name, layout, base_file, adapter_file, measure
):
    plans, sizes, columns = layout
    cost = f.cost(base, sizes)
    sha = cut.export(
        gg,
        src,
        cost,
        plans,
        name,
        keep=sizes if min(sizes) < cut.KEEP else cut.KEEP,
        destination=base_file,
    )
    book = m.base.decode(gg, base_file, sha)
    params = list(weights)
    a, b = params[g.SITE]
    params[g.SITE] = remap(a, columns, cut.BLOCK), b
    saved = q.fit.down_lora.export(
        gg, adapter_file, params, layers=q.LAYERS, alpha=RANK * 2
    )
    for i, ((a0, b0), (a1, b1)) in enumerate(zip(weights, saved, strict=True)):
        if not b0.equal(b1) or (i != g.SITE and not a0.equal(a1)):
            raise ValueError("Unintended weight edit")
        if i == g.SITE:
            for src_col, v in zip(columns, a1.split(cut.BLOCK, dim=1), strict=True):
                if src_col is None:
                    if v.count_nonzero():
                        raise ValueError("Unexpected adapter on restored channels")
                elif not a0[:, src_col * cut.BLOCK : (src_col + 1) * cut.BLOCK].equal(
                    v
                ):
                    raise ValueError("Adapter failed to follow retained channel")
    with f.apply(engine, book, saved):
        tests = measure()
    record = {
        "sha256": checksum(adapter_file),
        "model": sha,
        "tests": tests,
        "parameters": cost["parameters"]
        + sum(v.numel() for pair in saved for v in pair),
        "bytes": adapter_file.stat().st_size + base_file.stat().st_size,
        "adapter": adapter_file.stat().st_size,
        "widths": [n * cut.BLOCK for n in sizes],
    }
    print("Verified group file", name, record["bytes"], flush=True)
    return record


def study(engine, gg, book, small, src, base):
    import rule_product_digits as d

    tokens = d.restore_inputs(read(f.INPUTS))
    batches = {k: q.pack(engine, items) for k, items in tokens.items()}
    wide = q.core.remember(engine)[g.SITE]
    weights = f.p.c.parent(gg)
    surveys = {}
    selection = None
    expected = {k: s["baseline"] for k, s in f.records()["surveys"].items()}
    with narrow.narrower(engine, small), q.fit.attach(engine, q.LAYERS, weights):
        for k in q.SPLITS:
            selection, surveys[k] = g.measure(
                engine, batches[k], wide, weights[g.SITE], selection
            )
            if surveys[k]["baseline"] != expected[k]:
                raise ValueError("Changed starting predictions")
            print("Verified group interventions", k, flush=True)
    files = {
        name: publish(gg, src, engine, base, weights, batches, name, selection)
        for name in ARMS
    }
    with narrow.narrower(engine, small), q.fit.attach(engine, q.LAYERS, weights):
        if f.scores(engine, batches) != expected:
            raise ValueError("Failed to restore narrow predictions")
    return {"selection": selection, "surveys": surveys, "files": files}


def response(values):
    margins, correct = values
    if (
        len(margins) != 2 * q.N
        or len(correct) != 2 * q.N
        or not all(math.isfinite(x) for x in margins)
        or not all(type(x) is int and x in (0, 1) for x in correct)
    ):
        raise ValueError("Changed intervention result")


def validate(data, base):
    surveys = data["surveys"]
    selection = data["selection"]
    if set(surveys) != set(q.SPLITS) or set(data["files"]) != set(ARMS):
        raise ValueError("Missing split or deployment")
    for k, rec in surveys.items():
        baseline = rec["baseline"]
        response(baseline)
        if k == q.SPLITS[0]:
            if set(rec["singles"]) != {str(i) for i in range(cut.COUNT - 1)}:
                raise ValueError("Incomplete packed groups")
        elif rec["singles"]:
            raise ValueError("Additional selection split")
        if set(rec["bundles"]) != set(g.LABELS) or set(rec["combinations"]) != set(
            ARMS
        ):
            raise ValueError("Incomplete combination")
        for label, arms in {**rec["singles"], **rec["bundles"]}.items():
            kept = (
                label.startswith("remove")
                if not label.isdigit()
                else int(label) in g.partitions()[0]
            )
            if len(arms) != 3 or arms[0 if kept else 2] != baseline:
                raise ValueError("Mismatched reference")
            for v in arms:
                response(v)
        for v in rec["combinations"].values():
            response(v)
        if rec["combinations"][ARMS[-1]] != rec["bundles"]["remove-low"][2]:
            raise ValueError("Different deletion replay")
    if selection != g.select(surveys["discovery"]["singles"]):
        raise ValueError("Selection changed")
    parent = narrow.checked()["files"][PARENT]
    for name, rec in data["files"].items():
        _, sizes, _ = plan(name, selection)
        info = f.cost(base, sizes)
        widths = [n * cut.BLOCK for n in sizes]
        count = RANK * sum(n + m.HIDDEN for n in widths)
        removed = cut.KEEP - min(sizes)
        if (
            rec["widths"] != widths
            or rec["parameters"] != info["parameters"] + count
            or rec["adapter"] != parent["bytes"] - 2 * RANK * cut.BLOCK * removed
            or not 0
            <= rec["bytes"] - rec["adapter"] - info["bytes"]
            <= (255 if removed else 0)
            or set(rec["tests"]) != set(q.SPLITS)
        ):
            raise ValueError("Unmatched packed file")
        for v in rec["tests"].values():
            response(v)


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed group trial")
    validate(data, doc["config"]["base"]["cut"])
    for name, rec in data["files"].items():
        if (
            path(name).stat().st_size != rec["adapter"]
            or model(name).stat().st_size + rec["adapter"] != rec["bytes"]
        ):
            raise ValueError("Changed files")
    return data


def checked(file=None):
    data = records(file)
    for name, rec in data["files"].items():
        if (
            checksum(model(name)) != rec["model"]
            or checksum(path(name)) != rec["sha256"]
        ):
            raise ValueError("Changed packed edit")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    base = cfg["base"]["cut"]
    gg = m.base.tensors.library()
    src, _ = m.layer_trial.file_info(f.anchor.MODEL)
    book = m.base.decode(gg, src, base["parent"])
    small = narrow.verify_cut(gg, book, base)
    engine, _ = m.load_deployed(gg, book)
    before = m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, book, small, gg.GGUFReader(str(src)), base)
    if (
        cfg != config()
        or before != m.base.fingerprint(engine.model)
        or checksum(src) != base["parent"]
        or checksum(narrow.MODEL) != base["base"]
        or checksum(narrow.path(PARENT)) != cfg["base"]["shield"]
    ):
        raise ValueError("Unrestored source")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified signed group exchange", flush=True)


if __name__ == "__main__":
    run()
