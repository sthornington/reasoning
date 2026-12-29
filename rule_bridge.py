"""Transport a signed final-layer circuit across two physical feed-forward widths."""

import math

import channel_slots as slots
import rule_align as a
import rule_fifth as fifth
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

g, m = a.g, a.m
p, t = m.p, m.t
ROOT = a.ROOT / "transfer19"
DONE = ROOT / "fit.json"
N = 19
WIDTH = N * p.BLOCK
METHODS = ("copy", "matched", "reversed", "silent")
TEST = {**{label: g.t.PANELS[label] for label in a.TEST}, "Fifth": fifth}


def job():
    from campaign import Work

    return Work(
        "rule-bridge-fit",
        DONE,
        ("./torch-run", "rule_bridge.py"),
        (slots.done(N), a.DONE, fifth.INPUTS),
    )


def path(k):
    if k == "raw":
        return slots.base_path(N)
    if k not in METHODS:
        raise ValueError("Unknown bridge")
    return ROOT / (k + ".gguf")


def config():
    donor = a.checked()["files"]["same"]
    cfg = read(a.DONE)["config"]
    recipient = slots.checked(N)["files"][slots.SIZES[N]]
    if (
        recipient["widths"] != [WIDTH] * 26
        or recipient["parameters"] >= cfg["parameters"]
    ):
        raise ValueError("Incorrect physical width")
    return dict(
        version=1,
        methods=list(METHODS),
        donor=donor["sha256"],
        ids=cfg["input"]["selection"],
        teacher=cfg["teacher"],
        ridge=a.RIDGE,
        calibration=t.TOKENS,
        panels={k: b.TOKENS for k, b in TEST.items()},
        quantizer=checksum(t.b.f.o.LIB),
        **{k: recipient[k] for k in ("sha256", "parameters", "bytes")},
    )


def solve(source, target, anchors, weights):
    """Fit the change to the two projections with a common regularized inverse."""
    import torch

    if (
        source.ndim != 2
        or target.shape != source.shape
        or len(source) % 2
        or not len(source)
        or anchors.ndim != 2
        or anchors.size(1) != source.size(1)
        or weights.shape != (2 * p.K, source.size(1))
    ):
        raise ValueError("Wrong number of channels or examples")
    x = torch.cat([target, anchors]).double()
    w = weights.double()
    base = target.double() @ w.T
    desired = source.double() @ w.T
    wrong = desired.clone()
    wrong[:, : p.K] = desired[:, : p.K].reshape(-1, 2, p.K).flip(1).flatten(0, 1)
    residual = torch.cat([desired - base, wrong[:, : p.K] - base[:, : p.K]], 1)
    y = x.new_zeros((len(x), residual.size(1)))
    y[: len(target)] = residual
    gram = x @ x.T
    ridge = gram.diagonal().mean() * a.RIDGE
    if not torch.isfinite(gram).all() or not ridge > 0:
        raise ValueError("Invalid geometry")
    gram.diagonal().add_(ridge)
    delta = (x.T @ torch.linalg.solve(gram, y)).T
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid fit")
    fitted = w + delta[: len(w)]
    rev = torch.cat([w[: p.K] + delta[len(w) :], fitted[p.K :]])
    return {
        "copy": w,
        "matched": fitted,
        "reversed": rev,
        "silent": torch.cat([w[: p.K], torch.zeros_like(w[p.K :])]),
    }


def capture(body, inputs):
    records = []

    def remember(module, args):
        records.append(args[0][inputs[1]].float())

    layer = body.layers[p.LAYER].mlp
    hooks = [
        mod.register_forward_pre_hook(remember)
        for mod in (layer.gate_proj, layer.down_proj)
    ]
    try:
        m.s.x.forward(body, inputs)
    finally:
        for hook in hooks:
            hook.remove()
    if len(records) != 2:
        raise ValueError("Missing final block")
    return tuple(records)


def features(tok, body, bench, selected=None):
    import torch

    seqs = g.panel_prompts(bench)
    batches = []
    for start in range(0, len(seqs), g.GROUP):
        inputs, _ = g.payload(tok, seqs[start : start + g.GROUP])
        batches.append(capture(body, inputs))
    rows = [
        torch.cat([batch[j].view(2, g.GROUP, -1) for batch in batches], 1)
        for j in (0, 1)
    ]
    if selected is not None:
        ids = [2 * i + side for i in selected for side in (0, 1)]
        rows = [v[:, ids] for v in rows]
    return tuple(v.flatten(0, 1) for v in rows)


def training(tok, body, cfg):
    import torch

    groups = [features(tok, body, g.t.PANELS[k], cfg["teacher"][k]) for k in a.TRAIN]
    return tuple(torch.cat(x) for x in zip(*groups, strict=True))


def protect(tok, body):
    import torch

    riddles = [q for q in m.r.panels()["train"] if q.domain == "riddle"]
    x = capture(body, m.edit.g.payload(tok, riddles, "train"))
    ids, pts = t.calibration(tok, "cuda")
    y = capture(
        body, (ids, (torch.arange(len(ids), device=ids.device), pts[1][-len(ids) :]))
    )
    if (len(x[0]), len(y[0])) != (80, 136):
        raise ValueError("Wrong protected examples")
    return tuple(torch.cat(rows) for rows in zip(x, y, strict=True))


def load(gg, file, body):
    import bit_tensors

    reader = gg.GGUFReader(str(file))
    entries = {v.name: v for v in reader.tensors}
    for i, layer in enumerate(body.layers):
        matrices = [
            bit_tensors.decode(entries[name], "cuda") for name in t.b.f.o.names(i)
        ]
        t.core.assign(layer, matrices)
    return reader


def diagnostic(source, target, donor, weights):
    def rms(v):
        return float(v.square().mean().sqrt())

    a, b = (source.double() @ donor.double().T).chunk(2, 1)
    x, y = (target.double() @ weights.double().T).chunk(2, 1)
    return [rms(a - x), rms(b - y), rms(a.sigmoid() * a * b - x.sigmoid() * x * y)]


def same_backbone(donor, recipient):
    import numpy as np

    projections = {k for i in range(26) for k in t.b.f.o.names(i)}
    entries = {v.name: v for v in donor.tensors}
    if set(entries) != {v.name for v in recipient.tensors} or not projections <= set(
        entries
    ):
        raise ValueError("Different tensor sets")
    for v in recipient.tensors:
        if v.name in projections:
            continue
        other = entries[v.name]
        if other.tensor_type != v.tensor_type or not np.array_equal(other.data, v.data):
            raise ValueError("Non-MLP weights differ")


def experiment(engine, body, gg, cfg):
    import torch

    import bit_tensors

    donor_reader = gg.GGUFReader(str(a.path("same")))
    layer = body.layers[p.LAYER]
    mats = [bit_tensors.decode(v, "cuda") for v in p.values(donor_reader)]
    t.core.assign(layer, mats)
    ids = cfg["ids"]
    w = torch.cat([x[ids].float() for x in mats[:2]])
    columns = mats[2][:, ids].float()
    src, _ = training(engine.tok, body, cfg)
    print("Donor positions", len(src), flush=True)
    source = load(gg, path("raw"), body)
    same_backbone(donor_reader, source)
    x, energy = training(engine.tok, body, cfg)
    guards, guard_energy = protect(engine.tok, body)
    down = layer.mlp.down_proj.weight
    block, rows, share = m.edit.g.choose(torch.cat([energy, guard_energy]), down)
    span = p.spans(block, rows, WIDTH)
    out = down[:, span].float().clone()
    out[:, [i - span.start for i in rows]] = columns
    coeff = solve(src, x, guards, w)
    files, packed = {}, {}
    common = None
    for k, v in coeff.items():
        gate, up = v.chunk(2)
        sha = p.pack(
            gg,
            source,
            path(k),
            block,
            rows,
            (gate, up, out),
            cfg,
            base_path=path("raw"),
            width=WIDTH,
        )
        book = gg.GGUFReader(str(path(k)))
        gate, up, proj = [
            bit_tensors.decode(tensor, "cuda") for tensor in p.values(book)
        ]
        if common is not None and not torch.equal(proj, common):
            raise ValueError("Down projection differs across controls")
        common = proj
        packed[k] = torch.cat([gate[rows], up[rows]]).float()
        files[k] = {"sha256": sha, "delta": float((v - w).norm())}
        print("Packed", k, flush=True)
    if (
        not torch.equal(packed["matched"][p.K :], packed["reversed"][p.K :])
        or not torch.equal(packed["copy"][: p.K], packed["silent"][: p.K])
        or torch.count_nonzero(packed["silent"][p.K :])
    ):
        raise ValueError("Control does not isolate the signed channels")
    # Freeze every file before looking at test activations.
    checks = {key: features(engine.tok, body, b)[0] for key, b in TEST.items()}
    load(gg, a.path("same"), body)
    comparisons = {"fit": (src, x)}
    for key, b in TEST.items():
        comparisons[key] = (features(engine.tok, body, b)[0], checks[key])
    errors = {
        label: {k: diagnostic(left, right, w, v) for k, v in packed.items()}
        for label, (left, right) in comparisons.items()
    }
    return {
        "block": block,
        "rows": rows,
        "share": share,
        "files": files,
        "errors": errors,
    }


def validate(cfg, data):
    p.spans(data["block"], data["rows"], WIDTH)
    if (
        not 0 <= data["share"] < 1
        or set(data["files"]) != set(METHODS)
        or set(data["errors"]) != {"fit", *TEST}
    ):
        raise ValueError("Incomplete cross-width study")
    hashes = {cfg["sha256"]}
    for k, info in data["files"].items():
        if (
            path(k).stat().st_size != cfg["bytes"]
            or len(info["sha256"]) != 64
            or not 0 <= info["delta"] < math.inf
        ):
            raise ValueError("Incorrect file")
        hashes.add(info["sha256"])
    if len(hashes) != len(METHODS) + 1:
        raise ValueError("Identical deployments")
    for scores in data["errors"].values():
        if set(scores) != set(METHODS) or any(
            len(v) != 3 or not all(0 <= x < math.inf for x in v)
            for v in scores.values()
        ):
            raise ValueError("Invalid response comparisons")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed cross-width trial")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)

    def verify():
        if (
            checksum(path("raw")) != cfg["sha256"]
            or checksum(a.path("same")) != cfg["donor"]
        ):
            raise ValueError("Changed donors")

    verify()
    with g.model() as (engine, body, gg):
        data = experiment(engine, body, gg, cfg)
    verify()
    if cfg != config() or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("File changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(checked()["errors"])


if __name__ == "__main__":
    run()
