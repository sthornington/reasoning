"""Locate feed-forward outputs sensitive to both ways to reverse an answer."""

import math
from contextlib import contextmanager
from statistics import mean

import rule_switch as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c = r.cp
t, x = c.t, c.x
DONE = r.ROOT / "sites.json"
SPLITS = ("discovery", "replication")


def config():
    from trained_order import source_snapshot

    with source_snapshot():
        cfg = c.w.checked(r.BASE)
    return {
        "version": 1,
        "parent": cfg["parent"],
        "recipient": cfg["sha256"],
        "panels": [r.TOKENS[k] for k in SPLITS],
        "families": r.TASKS,
        "ranges": [list(p) for p in x.RANGES],
    }


def check_files(cfg):
    if (
        checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"]
        or checksum(t.path(r.BASE)) != cfg["recipient"]
    ):
        raise ValueError("Model changed")


def payload(tok, split, device):
    import torch

    if split not in SPLITS:
        raise ValueError("Not a scan panel")
    qs = r.validate_cases()[split]
    base = r.cached(split, "direct")
    seq, labels = [], []
    targets = [tok.encode(" " + q.answer, add_special_tokens=False) for q in qs]
    for i, q in enumerate(qs):
        a, b = targets[i], targets[i ^ 1]
        n = next(
            (j for j, (v, w) in enumerate(zip(a, b, strict=False)) if v != w), None
        )
        if n is None or a != targets[i ^ 3] or b != targets[i ^ 2]:
            raise ValueError("No well-defined counterfactual token")
        labels.append((a[n], b[n]))
        seq.append(base[r.live.DIRECT, q.prompt] + a[:n])
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device=device) for v in seq],
        batch_first=True,
        padding_value=tok.pad_token_id,
    )
    pos = (
        torch.arange(len(seq), device=device),
        ids.new_tensor([len(row) - 1 for row in seq]),
    )
    return (ids, pos), ids.new_tensor(labels)


def exchange(pos, mask):
    if mask not in (1, 2, 3):
        raise ValueError("Unknown donor")

    def hook(module, args, out):
        result = out.clone()
        result[pos] = out[pos][pos[0] ^ mask]
        return result

    return hook


def scan(engine, batch, sites):
    import torch

    body = t.core.backbone_of(engine)
    inputs, labels = batch
    _, pos = inputs

    def measure(hidden):
        margin = engine.model.lm_head(hidden).float().gather(1, labels)
        return (margin[:, 0] - margin[:, 1]).tolist()

    cache, before = x.trace(body, inputs)
    if not torch.equal(before, x.suffix(body, cache, pos, 0)):
        raise ValueError("Cache mismatch")
    layers = {}
    for i in sites:
        rows = []
        for mask in (1, 2, 3):
            handle = body.layers[i].mlp.down_proj.register_forward_hook(
                exchange(pos, mask)
            )
            try:
                out = x.suffix(body, cache, pos, i)
                if i == sites[len(sites) // 2] and not torch.equal(
                    out, x.forward(body, inputs)
                ):
                    raise ValueError("Changed exchange on full replay")
                rows.append(measure(out))
            finally:
                handle.remove()
        layers[str(i)] = rows
        print("Exchanged", len(layers), "/", len(sites), flush=True)
    if not torch.equal(before, x.forward(body, inputs)):
        raise ValueError("Exchange rollback failed")
    return {"base": measure(before), "layers": layers}


def effects(rows, domain):
    """Each family contributes all four directions with the same weight."""
    start = r.DOMAINS.index(domain) * 4
    a, b, stable = rows
    if not len(a) or len(a) % 8 or not len(a) == len(b) == len(stable):
        raise ValueError("Incomplete intervention")
    ids = [i for i in range(len(a)) if start <= i % 8 < start + 4]
    return tuple(mean(stable[i] - v[i] for i in ids) for v in (a, b))


def score(rows):
    return mean(min(effects(rows, domain)) for domain in r.DOMAINS)


def select(panel, bounds=x.RANGES):
    by_layer = {int(k): score(v) for k, v in panel["layers"].items()}
    best, quiet = [], []
    for a, b in bounds:
        leader = max(range(a, b), key=by_layer.get)
        best.append(leader)
        quiet.append(
            min((i for i in range(a, b) if i != leader), key=lambda i: abs(by_layer[i]))
        )
    return best, quiet


@contextmanager
def recipient(engine, gg):
    body = t.core.backbone_of(engine)
    with t.rollback(engine):
        for layer, weights in zip(body.layers, c.w.matrices(gg, r.BASE), strict=True):
            t.core.assign(layer, weights)
        yield body


def validate(data):
    a = data["discovery"]
    sites = sorted(i for group in select(a) for i in group)
    if set(data) != {"discovery", r.INTACT, r.BASE} or len(set(sites)) != 8:
        raise ValueError("Missing controls")
    for k, p in data.items():
        expected = range(t.b.f.N) if k == "discovery" else sites
        if set(p["layers"]) != set(map(str, expected)):
            raise ValueError("Unexpected sites")
        n = r.SIZES["discovery" if k == "discovery" else "replication"] * 8
        for rows in [p["base"], *(v for group in p["layers"].values() for v in group)]:
            if len(rows) != n or not all(math.isfinite(v) for v in rows):
                raise ValueError("Invalid margin")
        for rows in p["layers"].values():
            score(rows)


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed intervention")
    validate(doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-switch-sites",
        DONE,
        ("./torch-run", "rule_sites.py"),
        (r.INPUTS, c.w.DONE),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config()
    check_files(cfg)
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        first = scan(
            engine, payload(engine.tok, "discovery", "cuda"), list(range(t.b.f.N))
        )
        sites = sorted(i for group in select(first) for i in group)
        print("Frozen", select(first), flush=True)
        test = payload(engine.tok, "replication", "cuda")
        body = t.core.backbone_of(engine)
        before = x.forward(body, test[0])
        data = {"discovery": first, r.INTACT: scan(engine, test, sites)}
        with recipient(engine, gg):
            data[r.BASE] = scan(engine, test, sites)
        if not torch.equal(before, x.forward(body, test[0])):
            raise ValueError("Original changed")
    check_files(cfg)
    validate(data)
    if config() != cfg:
        raise ValueError("Changed source")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
