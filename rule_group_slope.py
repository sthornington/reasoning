"""Use the derivative of the weakest response margin to remove real packed groups."""

import itertools
import math
import random
import sys
from contextlib import ExitStack
from statistics import fmean

import rule_group_gate as gate
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, b, q, h, m, mix = gate.f, gate.b, gate.q, gate.h, gate.m, gate.mix
SOURCE = f.STUDIES[0]
PARENT = SOURCE.PARENT
ROOT = SOURCE.ROOT / "slope"
DONE = ROOT / "slope.json"
METHODS = ("path", "point", "random")
ARMS = tuple("slope-" + name for name in METHODS)
reset = "slope-restored"
CONTROLS = {a: (PARENT, mix.WIDE, *(k for k in ARMS if k != a)) for a in ARMS}
DROP = 3
SEED = 149752
PROBES = (2, 7, 13, 18, 23, 25)


def job():
    from campaign import Work

    return Work(
        "rule-group-slope", DONE, ("./torch-run", "rule_group_slope.py"), (SOURCE.DONE,)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown margin trial")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def signal_config():
    return {
        "version": 1,
        "source": read(SOURCE.DONE)["digest"],
        "selection": mix.old.r.PIN,
        "methods": list(METHODS),
        "drop": DROP,
        "seed": SEED,
        "probes": list(PROBES),
        "batch": m.BATCH,
    }


def config():
    return {**signal_config(), "version": 2, "padded_group": b.cut.COUNT - 1}


def bottleneck(logits, batch):
    """Fix each response's first weakest token and its closest competing token."""
    import torch

    row, col, labels = batch[1]
    ids = torch.arange(len(row), device=row.device)
    detached = logits.detach().clone()
    gold = detached[ids, labels]
    detached[ids, labels] = -torch.inf
    alt, rival = detached.max(1)
    gap = gold - alt
    worst = gap.new_full((len(batch[0]),), torch.inf).scatter_reduce_(
        0, row, gap, "amin"
    )
    tie = torch.where(gap == worst[row], ids, len(row))
    chosen = row.new_full(worst.shape, len(row)).scatter_reduce_(0, row, tie, "amin")
    if not torch.isfinite(worst).all() or (chosen >= len(row)).any():
        raise ValueError("Missing response")
    loss = (logits[chosen, labels[chosen]] - logits[chosen, rival[chosen]]).sum()
    return loss, col[chosen]


def contributions(x, gradient, columns, block):
    """Derivative for turning off a feature block everywhere or only at one position."""
    import torch

    n, length, width = x.shape
    if gradient.shape != x.shape or len(columns) != n or width % block:
        raise ValueError("Mismatched derivative")
    groups = (-gradient.float() * x.detach().float()).view(n, length, -1, block).sum(-1)
    point = groups[torch.arange(n, device=x.device), columns]
    return torch.stack([groups.sum(1), point], dim=1)


def slopes(engine, batch):
    import torch

    body = q.core.backbone_of(engine)
    features = {}

    def capture(module, args, i):
        x = args[0]
        if not x.requires_grad:
            x.requires_grad_(True)
        features[i] = x

    with torch.enable_grad(), ExitStack() as stack:
        for i, layer in enumerate(body.layers):
            stack.enter_context(
                layer.mlp.down_proj.register_forward_pre_hook(
                    lambda mod, args, i=i: capture(mod, args, i)
                )
            )
        logits = q.forward(engine, batch)
        loss, col = bottleneck(logits, batch)
        if list(features) != list(range(h.DEPTH)):
            raise ValueError("Missing projection")
        grads = torch.autograd.grad(loss, tuple(features.values()))
    rows = mix.margins(logits.detach(), batch)
    return rows, [
        contributions(x, grad, col, b.cut.BLOCK).cpu()
        for x, grad in zip(features.values(), grads, strict=True)
    ]


def sample(engine, split, book, cuts):
    import torch

    values = [[] for _ in cuts]
    base = {k: [] for k in mix.SIZES}
    with b.change(engine, book, cuts):
        for key, _, batch in mix.batches(engine, split):
            rows, deriv = slopes(engine, batch)
            base[key].extend(rows)
            for v, g in zip(values, deriv, strict=True):
                v.append(g)
        if base != mix.measure(engine, split):
            raise ValueError("Differentiation changed the original predictions")
    return base, [torch.cat(v).double().tolist() for v in values]


def weights():
    """Equal mass per skill, then per response within a skill."""
    tools = sum(mix.SIZES[k] for k in m.turns.KINDS)
    return [
        1.0 / (tools if key in m.turns.KINDS else n)
        for key, n in mix.SIZES.items()
        for _ in range(n)
    ]


def minimum(values, mass, *, padded=False):
    """Search all triples using their Gram matrix, including cancellation."""
    if len(mass) != len(values) or not mass or len(values[0]) <= DROP:
        raise ValueError("Invalid score matrix")
    cols = list(zip(*values, strict=True))
    gram = []
    for j, col in enumerate(cols):
        weighted = [v * w for v, w in zip(col, mass, strict=True)]
        gram.append(
            [
                sum(x * y for x, y in zip(weighted, other, strict=True))
                for other in cols[: j + 1]
            ]
        )
    if not all(math.isfinite(v) for row in gram for v in row):
        raise ValueError("Invalid derivatives")

    def score(ids):
        i, j, k = ids
        return (
            gram[i][i]
            + gram[j][j]
            + gram[k][k]
            + 2 * (gram[j][i] + gram[k][i] + gram[k][j])
        )

    pool = itertools.combinations(range(len(cols)), DROP)
    if padded:
        pool = (ids for ids in pool if ids[-1] == len(cols) - 1)
    return list(min(pool, key=score))


def select(original, signals):
    rng = random.Random(SEED)
    masks = {key: [] for key in METHODS}
    mass = weights()
    for removed, vals in zip(original, signals, strict=True):
        kept = [j for j in range(b.cut.COUNT) if j not in removed]
        if len(vals) != len(mass) or any(
            len(v) != 2 or any(len(row) != len(kept) for row in v) for v in vals
        ):
            raise ValueError("Lost response or channel")
        # The last physical block contains 96 padding channels. Keep the
        # entire block in the objective even when the choice is mandatory.
        padded = (b.cut.COUNT - 1) in kept
        other = sorted(rng.sample(range(len(kept) - int(padded)), DROP - int(padded)))
        if padded:
            other.append(len(kept) - 1)
        choices = [
            minimum([v[j] for v in vals], mass, padded=padded) for j in range(2)
        ] + [other]
        for k, ids in zip(METHODS, choices, strict=True):
            masks[k].append(sorted(removed + [kept[i] for i in ids]))
    for mask in masks.values():
        f.validate_mask(mask, [len(v) + DROP for v in original])
    return masks


def changes(before, after):
    mix.validate(before)
    mix.validate(after)
    return [
        b[0] - a[0] for k in mix.SIZES for a, b in zip(before[k], after[k], strict=True)
    ]


def prediction(removed, mask, signals):
    kept = [j for j in range(b.cut.COUNT) if j not in removed]
    ids = [i for i, j in enumerate(kept) if j in mask]
    if len(ids) != DROP or not set(removed) <= set(mask):
        raise ValueError("Mask is not a nested cut")
    return [[sum(row[j][i] for i in ids) for row in signals] for j in (0, 1)]


def stats(before, after, pred):
    obs = changes(before, after)

    def error(x):
        return fmean(abs(a - b) for a, b in zip(obs, x, strict=True))

    hits = f.g.paired(before)
    now = f.g.paired(after)
    return [
        len(now - hits),
        len(hits - now),
        fmean(map(abs, obs)),
        *(error(x) for x in pred),
    ]


def validate(data, source):
    original = source["original"]
    cuts = [len(r) + DROP for r in original]
    ref = source["files"][SOURCE.ARMS[0]]
    masks = select(original, data["selection"]["signals"])
    if (
        len(cuts) != h.DEPTH
        or len(data["selection"]["signals"]) != h.DEPTH
        or data["check"]["base"] != source["before"]
        or set(data["files"]) != set(ARMS)
    ):
        raise ValueError("Mismatched original or exports")
    if len({v["model"] for v in data["files"].values()}) != len(ARMS):
        raise ValueError("Identical cuts")
    for k in m.STAGES:
        panel = data[k]
        mix.validate(panel["base"])
        if set(panel["probes"]) != set(map(str, PROBES)):
            raise ValueError("Missing probe")
        for i in PROBES:
            if set(panel["probes"][str(i)]) != set(METHODS):
                raise ValueError("Missing intervention")
            for key, result in panel["probes"][str(i)].items():
                pred = (
                    prediction(
                        original[i], masks[key][i], data["selection"]["signals"][i]
                    )
                    if k == "selection"
                    else []
                )
                if not all(
                    math.isfinite(z) for z in stats(panel["base"], result, pred)
                ):
                    raise ValueError("Invalid prediction")
    for key, name in zip(METHODS, ARMS, strict=True):
        v = data["files"][name]
        f.validate_mask(v["mask"], cuts)
        if (
            v["mask"] != masks[key]
            or v["widths"] != [w - DROP * b.cut.BLOCK for w in ref["widths"]]
            or v["parameters"]
            != ref["parameters"]
            - DROP
            * b.cut.BLOCK
            * (3 * h.DEPTH * b.cut.f.HIDDEN + 4 * len(b.anchor.SITES))
            or v["adapter"] != path(name).stat().st_size
            or v["bytes"] != model(name).stat().st_size + v["adapter"]
            or not 0 < v["bytes"] < ref["bytes"]
            or set(v["tests"]) != set(m.STAGES)
        ):
            raise ValueError("Unmatched export")
        for scores in v["tests"].values():
            mix.validate(scores)
    if len({v["bytes"] for v in data["files"].values()}) != 1:
        raise ValueError("Unequal storage")


def records(file=None):
    doc = read(file or DONE)
    parent = read(SOURCE.DONE)
    if (
        doc["config"] != config()
        or digest(doc["data"]) != doc["digest"]
        or digest(parent["data"]) != parent["digest"]
    ):
        raise ValueError("Invalid study")
    validate(doc["data"], parent["data"])
    return doc["data"]


def checked(file=None):
    data = records(file)
    for name, v in data["files"].items():
        if checksum(path(name)) != v["sha256"] or checksum(model(name)) != v["model"]:
            raise ValueError("Changed physical model")
    return data


def probes(engine, split, old, books, cuts, reduced, base):
    cache, original = gate.cache_inputs(engine, split, old, cuts)
    if original != base:
        raise ValueError("Changed prefix replay")
    result = {}
    for i in reversed(PROBES):
        result[str(i)] = {}
        for key in METHODS:
            result[str(i)][key] = gate.comparison(
                engine, cache, old, books[key], cuts, i, [], alternative_cuts=reduced
            )
        print("Verified one-layer cuts", i, flush=True)
    return result


def experiment(gg, src, engine, source):
    original = source["original"]
    cuts = [len(mask) for mask in original]
    reduced = [n + DROP for n in cuts]
    params = dict(
        zip(b.anchor.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
    old = f.book_for(full, cuts, original)
    panels = mix.prepare(engine)
    train = panels["selection"]
    checkpoint = ROOT / "selection.json"
    cfg = signal_config()
    if checkpoint.is_file():
        frozen = read(checkpoint)
        if frozen["config"] != cfg or digest(frozen["data"]) != frozen["digest"]:
            raise ValueError("Stale slopes")
        selection = frozen["data"]
        with b.change(engine, old, cuts):
            if mix.measure(engine, train) != selection["base"]:
                raise ValueError("Stale margins")
    else:
        base, signals = sample(engine, train, old, cuts)
        selection = {"base": base, "signals": signals}
        tmp = checkpoint.with_suffix(".pending.json")
        write(tmp, {"config": cfg, "digest": digest(selection), "data": selection})
        tmp.replace(checkpoint)
    masks = select(original, selection["signals"])
    if len(set(map(digest, masks.values()))) != len(METHODS):
        raise ValueError("Identical proposals")
    print("Frozen three channel selections", flush=True)
    books = {k: f.book_for(full, reduced, mask) for k, mask in masks.items()}
    data = {"selection": selection, "check": {"base": source["before"]}, "files": {}}
    for k, split in panels.items():
        data[k]["probes"] = probes(
            engine, split, old, books, cuts, reduced, data[k]["base"]
        )

    def measure():
        return {k: mix.measure(engine, split) for k, split in panels.items()}

    reader = gg.GGUFReader(str(src))
    base = m.narrow.config()
    for name, key in zip(ARMS, METHODS, strict=True):
        current = books[key]
        spec = [{str(n): v} for n, v in zip(reduced, masks[key], strict=True)]
        with b.change(engine, current, reduced):
            scores = measure()
        v = m.files.publish(
            sys.modules[__name__],
            gg,
            reader,
            engine,
            base,
            current,
            spec,
            name,
            reduced,
            measure,
        )
        if v["tests"] != scores:
            raise ValueError("Export changed decisions")
        data["files"][name] = {**v, "mask": masks[key]}
    with b.change(engine, old, cuts):
        if measure() != {k: data[k]["base"] for k in panels}:
            raise ValueError("Changed parent")
    with b.change(engine, full, [0] * h.DEPTH):
        if mix.measure(engine, panels["check"]) != source["wide"]:
            raise ValueError("Wider rollback mismatch")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = SOURCE.checked()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(gg, src, engine, source)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed input or failed rollback")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified slope-guided removals", flush=True)


if __name__ == "__main__":
    run()
