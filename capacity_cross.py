"""Cross narrow and wide down-projection refits at identical physical capacity."""

from contextlib import ExitStack

import capacity_mix as m
from inquiry import write
from skills_probe import digest
from width_study import read

w, t = m.w, m.t
DONE = m.ROOT / "unfitted.json"
FULL, WIDE, NARROW = m.RAW
HI, LO = (w.d.key(n, "rawindividual") for n in (24, 14))
ENDPOINTS = {FULL: (HI, LO), WIDE: (HI, m.NARROW), NARROW: (m.WIDE, LO)}
POSITIONS = ("last", "earlier", "all")


def config():
    allocation = m.checked()
    cfg = m.config()
    for k, ref in ((HI, m.WIDE), (LO, m.NARROW)):
        raw = w.d.checked(k)
        if raw["indices"] != w.d.checked(ref)["indices"]:
            raise ValueError("Changed channel choices")
        cfg["endpoints"][k] = raw["sha256"]
    return {
        **cfg,
        "cross": 1,
        "selected": allocation["plans"][m.BEST],
        "base": allocation["files"][m.BEST],
        "catalog": w.TOKENS[1],
    }


def changed(k, chosen):
    if k not in m.RAW:
        raise ValueError("Unexpected treatment")
    top = set(chosen)
    all_layers = set(range(m.COUNT))
    return {FULL: all_layers, WIDE: top, NARROW: all_layers - top}[k]


def verify_file(gg, k, cfg):
    import numpy as np

    expected = {m.f.o.names(i)[2] for i in changed(k, cfg["selected"])}
    src, out = (gg.GGUFReader(str(m.path(model))) for model in (m.BEST, k))
    if not np.array_equal(src.data[: src.data_offset], out.data[: out.data_offset]):
        raise ValueError("Changed header")
    differences = set()
    for a, b in zip(src.tensors, out.tensors, strict=True):
        if a.name != b.name:
            raise ValueError("Changed tensor inventory")
        if not np.array_equal(a.data, b.data):
            differences.add(a.name)
    if differences != expected:
        raise ValueError("Uncontrolled change to physical model")


def replace(matrix, pos, mode):
    import torch.nn.functional as F

    if mode not in POSITIONS:
        raise ValueError("Unexpected position mask")

    def hook(module, args, out):
        new = F.linear(args[0], matrix, module.bias)
        if mode == "last":
            merged = out.clone()
            merged[pos] = new[pos]
            return merged
        if mode == "earlier":
            new[pos] = out[pos]
        return new

    return hook


def probe(engine, gg, cfg):
    import torch

    body = t.core.backbone_of(engine)
    sample = w.batches(engine.tok, "cuda")[1]
    before = m.x.forward(body, sample)
    scores = {}
    with t.rollback(engine):
        base = m.decode(gg, m.BEST)
        t.core.restore(engine, base)
        first = m.x.forward(body, sample)
        head = engine.model.lm_head
        scores[m.BEST] = {"all": w.measure(head(first))}
        for k in m.RAW:
            candidate = m.decode(gg, k)
            scores[k] = {}
            for mode in POSITIONS:
                with ExitStack() as stack:
                    for site in sorted(changed(k, cfg["selected"])):
                        layer = body.layers[site].mlp.down_proj
                        handle = layer.register_forward_hook(
                            replace(candidate[site][2], sample[1], mode)
                        )
                        stack.callback(handle.remove)
                    result = m.x.forward(body, sample)
                    scores[k][mode] = w.measure(head(result))
            t.core.restore(engine, candidate)
            if not torch.equal(result, m.x.forward(body, sample)):
                raise ValueError("Mismatch after reload")
            t.core.restore(engine, base)
            if not torch.equal(first, m.x.forward(body, sample)):
                raise ValueError("Mixed recipient rollback failed")
            print(k, "verified", flush=True)
    if not torch.equal(before, m.x.forward(body, sample)):
        raise ValueError("Parent rollback failed")
    return scores


def validate(cfg, data):
    files = data["files"]
    if set(files) != set(m.RAW) or set(data["scores"]) != {m.BEST, *m.RAW}:
        raise ValueError("Missing control")
    if len({meta["sha256"] for meta in [cfg["base"], *files.values()]}) != 4:
        raise ValueError("Repeated physical condition")
    for k, info in files.items():
        if (
            info != {**cfg["base"], "sha256": info["sha256"]}
            or len(info["sha256"]) != 64
            or info["bytes"] != m.path(k).stat().st_size
        ):
            raise ValueError("Unmatched budget")
    for k, measurements in data["scores"].items():
        if set(measurements) != ({"all"} if k == m.BEST else set(POSITIONS)):
            raise ValueError("Missing position mask")
        for v in measurements.values():
            w.validate_measure(v)


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed treatment or results")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "capacity-cross",
        DONE,
        ("./torch-run", "capacity_cross.py"),
        (m.DONE, t.receipt(LO), t.receipt(HI)),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config()
    m.sources(cfg)
    if m.checksum(m.path(m.BEST)) != cfg["base"]["sha256"]:
        raise ValueError("Wrong selected file")
    files = {}
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        books = {k: gg.GGUFReader(str(t.path(k))) for k in cfg["endpoints"]}
        for k, pair in ENDPOINTS.items():
            files[k] = m.export(gg, k, cfg["selected"], cfg, [books[j] for j in pair])
            verify_file(gg, k, cfg)
        data = {"files": files, "scores": probe(engine, gg, cfg)}
    m.sources(cfg)
    if config() != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {m.BEST: cfg["base"], **files}.items()
    ):
        raise ValueError("Weight files changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "digest": digest(data), "data": data})
    checked()


if __name__ == "__main__":
    run()
