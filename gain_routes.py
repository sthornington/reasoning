"""Treat all four actions as competitors at the frozen student's final gain."""

import math
import random

import evidence_gain as g
from inquiry import write
from skills_probe import digest
from width_study import read

e, m, t = g.e, g.m, g.t
PARENT = g.COMMON
TARGET, COMMON, SHUFFLED = m.ROUTES
LABELS = ("FACT", "WEB", "YES", "NO")
DONE = m.ROOT / "gain-routes.json"
SEED = 747233


def config():
    parent = g.checked()
    return {
        "version": 1,
        "source": parent["files"][PARENT],
        "prior": digest(parent),
        "labels": list(LABELS),
        "seed": SEED,
        "prompts": e.PROMPTS,
        "tokens": e.TOKENS,
        "limit": g.LIMIT,
        "ridge": g.RIDGE,
        "margin": g.MARGIN,
    }


def active_heads(hidden, groups):
    """Use each class's winning first token at the unedited readout."""
    import torch

    if hidden.ndim != 2 or len(hidden) != 96 or len(groups) != 4:
        raise ValueError("Wrong route fit group")
    if any(z.ndim != 2 or z.shape[1] != hidden.shape[1] or not len(z) for z in groups):
        raise ValueError("Changed readout dimensions")
    return torch.stack([rows[(hidden @ rows.T).argmax(1)] for rows in groups], 1)


def fit(hidden, groups):
    import torch

    choices = active_heads(hidden, groups)
    scores = (hidden[:, None, :] * choices).sum(2)
    idx = torch.arange(len(hidden), device=hidden.device)
    rival = choices[idx, 1 + scores[:, 1:].argmax(1)]
    verdict = choices[idx, 2 + scores[:, 2:].argmax(1)]
    fact = hidden * (choices[:, 0] - rival)
    web = hidden * (choices[:, 1] - verdict)
    polar = hidden * (choices[:, 2] - choices[:, 3])
    design = torch.cat([fact, web, polar])
    gap = fact[:72].sum(1)
    change = (-g.MARGIN - gap).clamp(max=0)
    change[48:60] = (g.MARGIN - gap[48:60]).clamp(min=0)
    rhs = design.new_zeros((len(design), 3))
    perm = random.Random(SEED).sample(range(72), 72)
    rhs[:72] = torch.stack([change, change.mean().expand_as(change), change[perm]], 1)
    result = g.solve(design, rhs)
    return dict(zip((TARGET, COMMON, SHUFFLED), result.T, strict=True))


def action(token, groups):
    return next((i for i, ids in enumerate(groups) if token in ids), 4)


def scores(choices):
    """Return first-token counts, leaving all non-action winners in the denominator."""
    if len(choices) != e.COUNT or any(
        type(v) != int or not 0 <= v <= 4 for v in choices
    ):
        raise ValueError("Unknown opening")
    right = [
        v >= 2 and v <= 3 if i % 4 in (0, 3) else v == 1
        for i, v in enumerate(choices[:48])
    ]
    return [
        sum(right[::4]) + sum(right[3::4]),
        sum(right[1::4]) + sum(right[2::4]),
        sum(all(right[i : i + 4]) for i in range(0, 48, 4)),
        choices[48:60].count(0),
        sum(v in (2, 3) for v in choices[60:72]),
        choices[:72].count(4),
    ]


def execute(engine, gg, cfg):
    import torch

    import action_bridge

    body = t.core.backbone_of(engine)
    head = engine.model.lm_head
    norm = body.norm.weight
    original = norm.detach().clone()
    reader = gg.GGUFReader(str(m.path(PARENT)))
    base = torch.from_numpy(g.norm_tensor(reader).data.ravel().copy()).to(norm)
    tokens = action_bridge.token_ids(engine)
    ids = [sorted(tokens[label]) for label in LABELS]
    if head.bias is not None or not all(
        i in v for i, v in zip((e.WEB, e.YES, e.NO), ids[1:], strict=True)
    ):
        raise ValueError("Different action vocabulary")
    groups = [head.weight[index].detach().cpu().double() for index in ids]
    old = head.weight[[e.WEB, e.YES, e.NO]].detach().cpu().double()
    encoded = e.encoded(engine.tok)
    batches = [
        [e.batch(rows[j:], engine.tok.pad_token_id, "cuda") for j in (0, 48)]
        for rows in encoded
    ]

    def capture(pair):
        return torch.cat([e.x.forward(body, p) for p in pair])

    def measure(h):
        choices = [action(v, ids) for v in head(h).argmax(1).tolist()]
        scores(choices)
        return choices

    first = e.x.forward(body, batches[0][0])
    edits, files, results = {}, {}, {}
    try:
        with t.rollback(engine):
            t.core.restore(engine, m.decode(gg, PARENT))
            norm.copy_(base)
            train = capture(batches[0])
            deltas = fit(train.cpu().double(), groups)
            before = [train, capture(batches[1])]
            if [
                g.features(z.cpu().double(), old)[1].tolist() for z in before
            ] != g.checked()["margins"][PARENT]:
                raise ValueError("Failed to reproduce the previous source")
            results[PARENT] = list(map(measure, before))
            for k, change in deltas.items():
                planned = (base.cpu().double() * (1 + change)).bfloat16().to(norm)
                actual = g.export(gg, reader, k, planned, source=PARENT)
                norm.copy_(planned)
                expected = [capture(pair) for pair in batches]
                norm.copy_(actual)
                if any(
                    not torch.equal(z, capture(pair))
                    for pair, z in zip(batches, expected, strict=True)
                ):
                    raise ValueError("Exported activations changed")
                results[k] = list(map(measure, expected))
                edits[k] = [
                    int((base != actual).sum()),
                    float((actual.double() / base.double() - 1).square().mean().sqrt()),
                ]
                norm.copy_(base)
                if not torch.equal(train, capture(batches[0])):
                    raise ValueError("Source rollback failed")
                files[k] = {**cfg["source"], "sha256": m.checksum(m.path(k))}
                print(k, list(map(scores, results[k])), flush=True)
    finally:
        norm.copy_(original)
    if not torch.equal(first, e.x.forward(body, batches[0][0])):
        raise ValueError("Original rollback failed")
    return {"files": files, "edits": edits, "results": results}


def validate(cfg, data):
    files = data["files"]
    source = cfg["source"]
    if (
        set(files) != set(m.ROUTES)
        or set(data["results"]) != {PARENT, *files}
        or set(data["edits"]) != set(files)
        or len({v["sha256"] for v in [source, *files.values()]}) != 4
    ):
        raise ValueError("Missing or identical routes")
    for k, v in files.items():
        count, rms = data["edits"][k]
        if (
            not 0 < count <= m.f.HIDDEN
            or not 0 < rms <= g.LIMIT + 0.005
            or not math.isfinite(rms)
            or v != {**source, "sha256": v["sha256"]}
        ):
            raise ValueError("Unexpected file size or gain edit")
    for pair in data["results"].values():
        if len(pair) != 2:
            raise ValueError("Missing diagnostic")
        for side in pair:
            scores(side)


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed route study")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work("gain-routes", DONE, ("./torch-run", "gain_routes.py"), (g.DONE,))


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(PARENT)) != cfg["source"]["sha256"]:
        raise ValueError("Wrong parent")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg)
    if cfg != config() or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {PARENT: cfg["source"], **data["files"]}.items()
    ):
        raise ValueError("Changed gain file")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
