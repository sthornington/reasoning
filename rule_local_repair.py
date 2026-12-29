"""Allocate local low-rank reconstructions by measured causal tool contrasts."""

import math

import rule_local_map as m
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, q, a = m.b, m.q, m.q.anchor
SOURCE = m.files.ALIGNED[0]
PARENT = SOURCE.ARMS[0]
ROOT = SOURCE.ROOT / "local"
DONE = ROOT / "repairs.json"
ARMS = ("local-high", "local-even", "local-low")
reset = "local-restored"
CONTROLS = {
    name: (PARENT, "during", "shield", *(other for other in ARMS if other != name))
    for name in ARMS
}
PIN = "ce76a1c34852cb68a2a68df9488d42fdbd875c97264965c76e1a27f163a18ebc"


def path(name):
    if name not in ARMS:
        raise ValueError("Unregistered repair")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return SOURCE.model(PARENT)


def job():
    from campaign import Work

    return Work(
        "rule-local-repair",
        DONE,
        ("./torch-run", "rule_local_repair.py"),
        (SOURCE.DONE, a.DONE),
    )


def config():
    return {
        "version": 1,
        "parent": read(SOURCE.DONE)["digest"],
        "inputs": PIN,
        "ranks": list(m.LEVELS),
        "ridge": m.RIDGE,
        "batch": m.BATCH,
        "training": digest([m.turns.material(), b.choice.examples(), b.supplements()]),
    }


def layout(groups, scores, name):
    return m.allocate(groups, scores, 1 - ARMS.index(name))


def validate(data, parent):
    widths = parent["widths"]
    groups = m.site_groups(widths)
    sites = sorted(i for g in groups for i in g)
    if set(data["maps"]) != set(m.STAGES) or set(data["files"]) != set(ARMS):
        raise ValueError("Incomplete comparison")
    for values in data["maps"].values():
        if set(values) != set(map(str, sites)):
            raise ValueError("Unmeasured site")
        for rows in values.values():
            if len(rows) != 48 or not all(
                len(row) == 2 and all(math.isfinite(x) for x in row) for row in rows
            ):
                raise ValueError("Invalid activation exchange")
    scores = m.ranking(groups, data["maps"]["selection"])
    sizes = set()
    for name, v in data["files"].items():
        ranks = layout(groups, scores, name)
        added = sum(
            (r - (4 if i in a.SITES else 0)) * (widths[i] + q.m.HIDDEN)
            for i, r in ranks.items()
        )
        if (
            v["ranks"] != [ranks.get(i, 4 if i in a.SITES else 0) for i in q.LAYERS]
            or v["parameters"] != parent["parameters"] + added
            or v["widths"] != widths
            or v["model"] != parent["model"]
            or v["bytes"] - v["adapter"] != parent["bytes"] - parent["adapter"]
            or not 0 <= v["adapter"] - parent["adapter"] - 2 * added < 65536
        ):
            raise ValueError("Wrong allocation cost")
        sizes.add((v["parameters"], v["bytes"]))
    if len(sizes) != 1 or len({v["sha256"] for v in data["files"].values()}) != 3:
        raise ValueError("Different costs or identical edits")
    names = {"during", PARENT, *ARMS}
    if set(data["scores"]) != names:
        raise ValueError("Missing references")
    for tests in data["scores"].values():
        if set(tests) != {*m.turns.KINDS, "product", *b.SKILLS[2:]}:
            raise ValueError("Missing task")
        for skill, rows in tests.items():
            n = 12 if skill in m.turns.KINDS else (32 if skill == "product" else 8)
            if len(rows) != n or not all(
                type(ok) is bool and 0 <= loss < math.inf for ok, loss in rows
            ):
                raise ValueError("Invalid response scores")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed inputs or results")
    validate(data, SOURCE.records()["files"][PARENT])
    if any(
        path(name).stat().st_size != v["adapter"] for name, v in data["files"].items()
    ):
        raise ValueError("Changed adapter size")
    return data


def checked(file=None):
    data = records(file)
    if (
        any(checksum(path(name)) != v["sha256"] for name, v in data["files"].items())
        or checksum(SOURCE.model(PARENT)) != data["files"][ARMS[0]]["model"]
    ):
        raise ValueError("Changed deployment")
    return data


def study(gg, engine, source):
    panels = m.inputs(engine.tok)
    if digest(panels) != PIN:
        raise ValueError("Unexpected examples")
    train, check = (panels[k] for k in m.STAGES)
    base = source["files"][PARENT]
    widths = base["widths"]
    groups = m.site_groups(widths)
    sites = sorted(i for g in groups for i in g)
    wide = q.core.remember(engine)
    original = dict(
        zip(a.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    sliced = {}
    for i, pair in original.items():
        n = m.files.cut.COUNT - widths[i] // m.files.cut.BLOCK
        _, sliced[i] = b.slice_layer(
            wide[i], pair, source["plans"][i][str(n)], m.files.cut.BLOCK
        )
    packed = q.m.base.decode(gg, SOURCE.model(PARENT), base["model"])
    tests = b.batches(engine, check)

    def measure():
        return b.choice.measure(engine, tests)

    with q.fit.attach(engine, a.SITES, list(original.values())):
        scores = {"during": measure()}
    with b.f.apply(engine, packed, list(sliced.values()), sites=a.SITES):
        old = b.batches(engine, m.files.aligned(b.inputs(engine.tok))["check"])
        if b.choice.measure(engine, old) != base["tests"]["check"]:
            raise ValueError("Failed parent replay")
        scores[PARENT] = measure()
        discovery = m.survey(engine, train, wide, original, sites)
        rank = m.ranking(groups, discovery)
        selected = {name: layout(groups, rank, name) for name in ARMS}
        solutions = m.fit(engine, train, wide, original, sites)
        replication = m.survey(engine, check, wide, original, sites)
        if scores[PARENT] != measure():
            raise ValueError("Parent predictions changed")
    files = {}
    prior = sum(t.numel() for pair in sliced.values() for t in pair)
    for name, ranks in selected.items():
        edited, weights = m.adapters(sliced, solutions, ranks)
        with b.f.apply(engine, packed, [], sites=[]):
            with q.fit.attach(engine, edited, m.effective(weights)):
                expected = measure()
            saved = q.fit.down_lora.export(
                gg, path(name), weights, layers=edited, alpha=8
            )
            with q.fit.attach(engine, edited, m.effective(saved)):
                scores[name] = measure()
            if scores[name] != expected:
                raise ValueError("Unstable reload")
        size = path(name).stat().st_size
        files[name] = {
            "model": base["model"],
            "widths": widths,
            "adapter": size,
            "bytes": base["bytes"] - base["adapter"] + size,
            "sha256": checksum(path(name)),
            "parameters": base["parameters"]
            - prior
            + sum(t.numel() for pair in saved for t in pair),
            "ranks": [ranks.get(i, 4 if i in original else 0) for i in q.LAYERS],
        }
        print("Verified", name, size, flush=True)
    with q.fit.attach(engine, a.SITES, list(original.values())):
        if scores["during"] != measure():
            raise ValueError("Failed rollback")
    return {
        "maps": {"selection": discovery, "check": replication},
        "files": files,
        "scores": scores,
    }


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    source = SOURCE.checked()
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(gg, engine, source)
    if (
        before != q.m.base.fingerprint(engine.model)
        or cfg != config()
        or checksum(src) != sha
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified local repairs", flush=True)


if __name__ == "__main__":
    run()
