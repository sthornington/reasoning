"""Teach the existing rank-four factors to ignore an unrelated measurement."""

import math
from contextlib import ExitStack

import rule_card_contrast as e
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c, b, m, q, old = e.c, e.b, e.m, e.q, e.old
PARENT = e.PARENT
ROOT = e.ROOT / "pull"
DONE = ROOT / "files.json"
ARMS = ("pull-matched", "pull-rotated", "pull-reverse")
reset = "pull-restored"
CONTROLS = {
    a: (PARENT, c.mix.WIDE, e.ARMS[0], *(k for k in ARMS if k != a)) for a in ARMS
}
SITES = tuple(old.r.a.SITES)


def job():
    from campaign import Work

    return Work(
        "rule-card-pull", DONE, ("./torch-run", "rule_card_pull.py"), (e.DONE, old.DONE)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown adapter repair")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return old.model(PARENT)


def config():
    material = m.turns.material()
    verified = {x[3]: x[0] for x in m.turns.lessons.lessons()}
    for groups, stride in zip(material, (2, 4), strict=True):
        for j in range(stride):
            cases = [
                verified[tuple(g[i]["gold"] for i in (0, 1, 5))]
                for g in groups[j::stride]
            ]
            names = [q["name"] for q in cases]
            if (
                len(set(names)) != 6
                or names[::2] != names[1::2]
                or [q["above"] for q in cases] != [True, False] * 6
            ):
                raise ValueError("Changed ordering of matched topics")
    return {
        "version": 1,
        "reference": read(e.DONE)["digest"],
        "parent": read(old.DONE)["digest"],
        "material": digest(material),
        "arms": list(ARMS),
        "sites": list(SITES),
        "ridge": c.RIDGE,
        "batch": m.BATCH,
        "guard": c.GUARDS,
        "split": old.r.PIN,
    }


def gather(engine, items, train=None):
    """Use the same 48 interleaved prompts as the signed edit, then protected endpoints."""
    import torch

    body = q.core.backbone_of(engine)
    xs = {i: [] for i in SITES}

    def collect(ids, pos):
        with ExitStack() as stack:
            for i in SITES:

                def take(module, args, i=i):
                    xs[i].append(args[0][pos])

                stack.enter_context(
                    body.layers[i].mlp.down_proj.register_forward_pre_hook(take)
                )
            c.h.replay.forward(body, (ids, pos))

    for ids, (rows, cols, _) in c.opening_batches(engine, items):
        collect(ids, (rows, cols))
    if train is not None:
        for key, _, (ids, (rows, cols, labels)) in c.mix.batches(engine, train):
            ends = rows.bincount().cumsum(0) - 1
            starts = torch.cat([ends.new_zeros(1), ends[:-1] + 1])
            if not (labels[ends] == 2).all() or not (starts < ends).all():
                raise ValueError("Incorrect protected positions")
            idx = ends if key in m.turns.KINDS[:4] else torch.cat([starts, ends])
            collect(ids, (rows[idx], cols[idx]))
    out = {i: torch.cat(v) for i, v in xs.items()}
    if any(len(x) != 48 + (0 if train is None else c.GUARDS) for x in out.values()):
        raise ValueError("Missing activation")
    return out


def targets(x, a):
    """Only change the supplied-card opening with the irrelevant measurement."""
    import torch

    if len(x) < 48 or x.shape[1] != a.shape[1] or len(a) != 4:
        raise ValueError("Wrong factor coordinates")
    coeff = x[:48].float() @ a.float().T
    delta = coeff[1::4] - coeff[3::4]
    trial = torch.zeros((len(x), 3, 4), device=x.device, dtype=torch.float32)
    trial[3:48:4] = torch.stack([delta, delta.roll(-2, 0), -delta], dim=1)
    return trial


def fit(x, a):
    """One ridge system for all three controls. Measure the rounded change."""
    import torch

    y = targets(x, a).flatten(1).double()
    features = x.double()
    gram = features @ features.T
    penalty = c.RIDGE * gram.diag().mean()
    if not penalty > 0:
        raise ValueError("Inactive layer")
    gram.diagonal().add_(penalty)
    change = (torch.linalg.solve(gram, y).T @ features).reshape(3, *a.shape)
    factors = (a.double()[None] + change).to(a.dtype)
    pred = features @ (factors.double() - a.double()).transpose(-1, -2)
    actual = y.reshape(len(x), 3, 4).transpose(0, 1)
    norm = actual.square().sum((1, 2))
    error = (pred[:, :48] - actual[:, :48]).square().sum((1, 2)) / norm
    leak = pred[:, 48:].square().sum((1, 2)) / norm
    stats = torch.stack([norm.sqrt(), error, leak], 1)
    if not torch.isfinite(stats).all() or not (norm > 0).all():
        raise ValueError("Invalid factor update")
    return list(zip(factors.unbind(), stats.tolist(), strict=True))


def activation(engine, items, params, inputs, choice):
    """Use the clean-mate differences only at the known decision position."""
    import torch

    body = q.core.backbone_of(engine)
    shifts = {}
    for i, (a, w) in params.items():
        coeff = targets(inputs[i], a)
        z = torch.zeros_like(coeff[:, 0]) if choice is None else coeff[:, choice]
        shifts[i] = 2 * (z @ w.float().T)
    rows = []
    for j, batch in enumerate(c.opening_batches(engine, items)):
        u, v, gold = batch[1]
        pos = u, v
        with ExitStack() as stack:
            for i in SITES:

                def add(module, args, out, i=i, pos=pos, j=j):
                    adjusted = out.clone()
                    block = shifts[i][j * m.BATCH : (j + 1) * m.BATCH]
                    adjusted[pos] = (out[pos].float() + block).to(out)
                    return adjusted

                stack.enter_context(
                    body.layers[i].mlp.down_proj.register_forward_hook(add)
                )
            rows += c.metric(q.forward(engine, batch), gold)
    c.check_rows(rows)
    return rows


def validate(data, parent, reference):
    if data["before"] != reference["before"] or set(data["files"]) != set(ARMS):
        raise ValueError("Changed baseline")
    hashes = {parent["sha256"]}
    for name, v in data["files"].items():
        if any(
            v[k] != parent[k]
            for k in ("widths", "bytes", "adapter", "model", "parameters")
        ) or (
            v["adapter"] != path(name).stat().st_size
            or v["bytes"] != v["adapter"] + model(name).stat().st_size
        ):
            raise ValueError("Mismatched budget")
        hashes.add(v["sha256"])
        for kind in ("weight", "activation"):
            if set(v[kind]) != set(e.PANELS):
                raise ValueError("Missing held-out wording")
            for key, rows in v[kind].items():
                c.check_rows(rows)
                if kind == "activation" and any(
                    row != data["before"][key][j]
                    for j, row in enumerate(rows)
                    if j % 4 != 3
                ):
                    raise ValueError("Untargeted opening changed")
        if set(v["fit"]) != set(map(str, SITES)) or any(
            len(stats) != 3
            or stats[0] <= 0
            or not all(0 <= r < math.inf for r in stats)
            for stats in v["fit"].values()
        ):
            raise ValueError("Invalid fit")
    for site in SITES:
        norms = [v["fit"][str(site)][0] for v in data["files"].values()]
        if not math.isclose(max(norms), min(norms), rel_tol=1e-8):
            raise ValueError("Mismatched change strength")
    if len(hashes) != 4:
        raise ValueError("Duplicate adapters")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed pull experiment")
    source = read(old.DONE)
    other = read(e.DONE)
    if any(digest(v["data"]) != v["digest"] for v in (source, other)):
        raise ValueError("Changed controls")
    validate(doc["data"], source["data"]["files"][PARENT], other["data"])
    return doc["data"]


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(n)) != v["sha256"] for n, v in data["files"].items()
    ):
        raise ValueError("Changed physical weights")
    return data


def experiment(engine, gg, parent, source, ref):
    import torch

    groups = e.inputs(engine.tok)
    train = c.mix.prepare(engine)["selection"]
    if m.openings(train) != groups["Select"]:
        raise ValueError("Wrong fit split")
    layout = parent["layouts"][PARENT]
    book = c.h.copies(engine, gg, source, all_masks=True)
    params = {i: book[i][layout[i]][1] for i in SITES}
    with b.change(engine, book, layout):
        x = gather(engine, groups["Select"], train)
        frozen = {i: fit(x[i], params[i][0]) for i in SITES}
        print("Frozen all input factors", flush=True)
        before = c.measure(engine, {key: groups[key] for key in ("Rank", *e.PANELS)})
        if before != ref["before"]:
            raise ValueError("Original first actions changed")
        tests = {k: groups[k] for k in e.PANELS}
        observed = {k: gather(engine, items) for k, items in tests.items()}
        for key, items in tests.items():
            if activation(engine, items, params, observed[key], None) != before[key]:
                raise ValueError("Zero intervention changed responses")
        acts = {
            name: {
                k: activation(engine, items, params, observed[k], j)
                for k, items in tests.items()
            }
            for j, name in enumerate(ARMS)
        }
        expected = {k: before[k] for k in e.PANELS}
        if c.measure(engine, tests) != expected:
            raise ValueError("Activation rollback failed")

    base = parent["files"][PARENT]
    packed = q.m.base.decode(gg, model(ARMS[0]), base["model"])
    data = {"before": before, "files": {}}
    for j, name in enumerate(ARMS):
        factors = [(frozen[i][j][0], params[i][1]) for i in SITES]
        edited = [{n: book[i][n]} for i, n in enumerate(layout)]
        for i, pair in zip(SITES, factors, strict=True):
            edited[i][layout[i]] = (book[i][layout[i]][0], pair)
        with b.change(engine, edited, layout):
            weight = c.measure(engine, tests)
        saved = q.fit.down_lora.export(gg, path(name), factors, layers=SITES, alpha=8)
        if any(
            not torch.equal(a, b1.to(a))
            for p, z in zip(factors, saved, strict=True)
            for a, b1 in zip(p, z, strict=True)
        ):
            raise ValueError("Reload changed the adapter")
        with b.f.apply(engine, packed, saved, sites=SITES):
            if c.measure(engine, tests) != weight:
                raise ValueError("Deployment changed predictions")
        with b.change(engine, book, layout):
            if c.measure(engine, tests) != expected:
                raise ValueError("Weight rollback failed")
        data["files"][name] = {
            **{
                k: base[k]
                for k in ("model", "widths", "bytes", "adapter", "parameters")
            },
            "sha256": checksum(path(name)),
            "activation": acts[name],
            "weight": weight,
            "fit": {str(i): frozen[i][j][1] for i in SITES},
        }
        print("Verified transfer and rollback", name, flush=True)
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parent = old.checked()
    source = old.r.SOURCE.checked()
    ref = e.checked()
    gg, src, sha, engine = c.mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(engine, gg, parent, source, ref)
    if (
        cfg != config()
        or checksum(src) != sha
        or fingerprint != q.m.base.fingerprint(engine.model)
    ):
        raise ValueError("Changed source or incomplete rollback")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified three equal-size adapters", flush=True)


if __name__ == "__main__":
    run()
