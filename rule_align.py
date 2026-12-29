"""Learn a signed gate correction from short responses on teacher-solved pairs."""

import math
import shutil

import rule_guidance as g
from binding_portable import checksum
from inquiry import write
from signed_transfer import answers
from skills_probe import digest
from width_study import read

m = g.m
ROOT = g.ROOT / "align"
DONE = ROOT / "fit.json"
TRAIN = ("Development", "Replication")
TEST = ("Confirmation", "Fourth")
METHODS = ("same", "pooled", "opposite")
RIDGE = 0.005


def teaching():
    chosen = {}
    for name, count in zip(TRAIN, (69, 59), strict=True):
        b = g.t.PANELS[name]
        ids = answers(b.questions(), b.checked("teacher", 768)[0]["rows"])
        if len(ids) != count or not ids <= set(range(72)):
            raise ValueError("Changed teacher filter")
        chosen[name] = sorted(ids)
    return chosen


def config():
    cfg = g.config()
    if cfg != read(g.DONE)["config"]:
        raise ValueError("Changed causal panel")
    base, _ = m.config()
    return {
        "version": 1,
        "input": cfg,
        "teacher": teaching(),
        "methods": list(METHODS),
        "ridge": RIDGE,
        "bytes": base["bytes"],
        "parameters": base["parameters"],
    }


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown alignment")
    return ROOT / (k + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-align",
        DONE,
        ("./torch-run", "rule_align.py"),
        (g.DONE, *(g.t.PANELS[name].marker("teacher", 768) for name in TRAIN)),
    )


def direction(w):
    if w.ndim != 2 or len(w) != 24:
        raise ValueError("Expected 24 signed gate rows")
    a, b = w.double().chunk(2)
    return (a - b).mean(0) * 0.5


def solve(short, long, anchors, gate):
    import torch

    if (
        short.ndim != 2
        or long.shape != short.shape
        or not len(short)
        or len(short) % 2
        or anchors.ndim != 2
        or anchors.size(1) != short.size(1)
        or gate.shape != (24, short.size(1))
    ):
        raise ValueError("Invalid fit inputs")
    x = torch.cat((long, short, anchors)).double()
    if not torch.isfinite(x).all() or not torch.isfinite(gate).all():
        raise ValueError("Nonfinite response")
    w = direction(gate)
    brief = short.double() @ w
    other = brief.view(-1, 2).flip(1).reshape(-1)
    targets = torch.stack((brief, (brief + other) * 0.5, other), 1)
    y = x.new_zeros((len(x), len(METHODS)))
    y[: len(long)] = targets - (long.double() @ w)[:, None]
    gram = x @ x.T
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    coeff = x.T @ torch.linalg.solve(gram, y)
    if not torch.isfinite(coeff).all():
        raise ValueError("Invalid fit")
    return {key: coeff[:, i] for i, key in enumerate(METHODS)}


def features(engine, body, panel):
    import torch

    groups = [[], []]
    seqs = g.prompts(panel)
    for start in range(0, len(seqs), g.GROUP):
        batch, _ = g.payload(engine.tok, seqs[start : start + g.GROUP])
        x = m.edit.g.capture(body, batch)[0]
        for target, block in zip(groups, x.chunk(2), strict=True):
            target.append(block)
    return tuple(torch.cat(rows) for rows in groups)


def patch(gg, cfg, source, k, gate, delta):
    import numpy as np
    import torch

    import bit_tensors
    from ffn_residual import pack

    layer = m.p.values(source)[0]
    ids = cfg["input"]["selection"]
    updates = delta[None].expand(12, -1)
    target = gate.double() + torch.cat((updates, -updates))
    encoded = pack(target.float().contiguous().cpu().numpy(), kind=12)
    stride = 3072 // 256 * 144
    if encoded.shape != (24, stride) or layer.data.nbytes != 6144 * stride:
        raise ValueError("Bad row shape")
    dst = path(k)
    tmp = dst.with_suffix(".partial")
    shutil.copyfile(m.t.path(m.BASE), tmp)
    with tmp.open("r+b") as out:
        for i, row in zip(ids, encoded, strict=True):
            out.seek(layer.data_offset + i * stride)
            out.write(row.tobytes())
    saved = gg.GGUFReader(str(tmp))
    new = m.p.values(saved)[0]
    m.edit.inv.verify_bytes(source.data, saved.data, layer.data_offset, stride, ids)
    if (
        tmp.stat().st_size != cfg["bytes"]
        or new.data_offset != layer.data_offset
        or not np.array_equal(new.data.reshape(6144, stride)[ids], encoded)
        or sum(int(v.n_elements) for v in saved.tensors) != cfg["parameters"]
    ):
        raise ValueError("Changed physical layout")
    sha = checksum(tmp)
    if dst.exists() and checksum(dst) != sha:
        raise ValueError("Different existing fit")
    tmp.replace(dst)
    return sha, bit_tensors.decode(new, "cuda")[ids].float()


def metrics(brief, long, anchors, gate, changed):
    before = direction(gate)
    after = direction(changed)

    def rms(x):
        return float(x.square().mean().sqrt())

    return [
        rms(long.double() @ after - brief.double() @ before),
        rms(brief.double() @ (after - before)),
        rms(anchors.double() @ (after - before)),
    ]


def fit(engine, body, gg, cfg):
    import torch

    import bit_tensors

    ids = cfg["input"]["selection"]
    source = gg.GGUFReader(str(m.t.path(m.BASE)))
    gate = bit_tensors.decode(m.p.values(source)[0], "cuda")[ids].float()
    if not torch.equal(gate, body.layers[m.p.LAYER].mlp.gate_proj.weight[ids].float()):
        raise ValueError("Wrong gate")
    fit_pairs = [[], []]
    for label in TRAIN:
        features_ab = features(engine, body, label)
        include = [2 * i + j for i in cfg["teacher"][label] for j in (0, 1)]
        for bank, values in zip(fit_pairs, features_ab, strict=True):
            bank.append(values[include])
    brief, long = [torch.cat(bank) for bank in fit_pairs]
    anchors = m.edit.f.protected(engine, body)
    changes = solve(brief, long, anchors, gate)
    weights = {"original": gate}
    files = {}
    for k, w in changes.items():
        sha, packed = patch(gg, cfg, source, k, gate, w)
        files[k] = {"sha256": sha, "norm": float(w.norm())}
        weights[k] = packed
    checks = {"fit": (brief, long)}
    for label in TEST:
        checks[label] = features(engine, body, label)
    results = {
        panel: {k: metrics(a, b, anchors, gate, w) for k, w in weights.items()}
        for panel, (a, b) in checks.items()
    }
    return {"files": files, "errors": results}


def validate(cfg, data):
    if set(data["files"]) != set(METHODS) or set(data["errors"]) != {"fit", *TEST}:
        raise ValueError("Missing comparisons")
    seen = {cfg["input"]["model"]}
    for k, item in data["files"].items():
        if (
            not 0 < item["norm"] < math.inf
            or path(k).stat().st_size != cfg["bytes"]
            or item["sha256"] in seen
            or len(item["sha256"]) != 64
        ):
            raise ValueError("Invalid alignment")
        seen.add(item["sha256"])
    for panel in data["errors"].values():
        if (
            set(panel) != {"original", *METHODS}
            or panel["original"][1:] != [0, 0]
            or any(
                len(values) != 3 or not all(0 <= x < math.inf for x in values)
                for values in panel.values()
            )
        ):
            raise ValueError("Malformed fit errors")


def checked():
    cfg = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed alignment")
    validate(cfg, doc["data"])
    return doc["data"]


def run():
    cfg = config()
    g.checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    with g.model() as (engine, body, gg):
        data = fit(engine, body, gg, cfg)
    if cfg != config() or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed file")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(checked()["errors"])


if __name__ == "__main__":
    run()
