"""Trade six small adapter tails for two measured changes at fixed parameter count."""

import argparse
import itertools
import math
from statistics import mean

import order_control as c
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read
from work_orientation import energy

o, f, d = c.o, c.f, c.d
SMALL = 4
COUNT = 6


def marker(kind):
    return o.marker(kind).with_name("pair.json")


def arms(kind):
    f.marker(kind)
    return [k for k in f.PAIRS if f.family(k) == kind]


def examples():
    # The opposite inequality from the twelve order pairs fitted by order_reflect.
    catalog = read(f.e.SNAPSHOT)
    prompts = []
    target = []
    for ex in f.lessons():
        q = ex[0]
        if q["above"] == (list(f.e.task.TOPICS).index(q["name"]) % 2 == 0):
            continue
        for last in (False, True):
            rows = f.rows(ex, catalog, last)
            for i in (0, 4):
                r = rows[i]
                prompts.append((r["system"], r["user"]))
                target.append(r["gold"].split()[0])
    if (
        len(prompts) != 48
        or len(set(prompts)) != 48
        or set(prompts) & set(f.panel("training"))
        or target[1::2] != ["WEB"] * 24
        or target[::4] != target[2::4]
        or set(target[::2]) != {"YES", "NO"}
    ):
        raise ValueError("Unmatched decision panel")
    return prompts, target


def config(kind):
    cfg = c.config(kind)
    return {
        **cfg,
        "selection": digest(examples()),
        "small": SMALL,
        "count": COUNT,
        "baseline": f.l.config()["base_parameters"]
        - (f.l.cut.SAVED if kind == "cut" else 0),
    }


def sources(g, cfg, device):
    pad, full = [
        f.r.b.load_adapter(
            g, f.path(k), cfg["source"][k], cfg["width"], device=device, rank=o.RANK
        )
        for k in o.arms(cfg["kind"])[:2]
    ]
    parent = []
    for i, ((x, y), (u, v)) in enumerate(zip(pad, full, strict=True)):
        if (
            not x[: d.RANK].equal(u[: d.RANK])
            or not y[:, : d.RANK].equal(v[:, : d.RANK])
            or x[d.RANK :].any()
            or y[:, d.RANK :].any()
            or bool(u[d.RANK :].any()) != (i in cfg["sites"])
            or bool(v[:, d.RANK :].any()) != (i in cfg["sites"])
        ):
            raise ValueError("Wrong layers or padding")
        parent.append((x[: d.RANK].contiguous(), y[:, : d.RANK].contiguous()))
    return parent, full


def mix(parent, full, sites):
    if len(sites) != len(set(sites)) or not set(sites) <= set(range(len(parent))):
        raise ValueError("Invalid site set")
    return [
        y if i in sites else x
        for i, (x, y) in enumerate(zip(parent, full, strict=True))
    ]


def donors(parent, sites):
    # Minimize the sum of squared matrix changes, excluding the four candidates.
    reduced = {}
    costs = []
    for i, (a, b) in enumerate(parent):
        if i in sites:
            costs.append(None)
            continue
        reduced[i], residual = c.shorten(a, b, rank=SMALL)
        costs.append(residual**2 * energy(a.cpu().double(), b.cpu().double()))
    ids = sorted(sorted(reduced, key=costs.__getitem__)[:COUNT])
    if len(ids) != COUNT or COUNT * (d.RANK - SMALL) != 2 * o.EXTRA:
        raise ValueError("Invalid rank budget")
    return [reduced[i] if i in ids else x for i, x in enumerate(parent)], costs, ids


def save(g, path, params):
    # llama.cpp uses a unit multiplier when alpha is zero, regardless of layer rank.
    # Absorb the original factor of two into B, exactly representable in fp16.
    stored = [(a, b * o.SCALE) for a, b in params]
    fresh = d.export(g, path, stored, alpha=0)
    restored = [(a, b / o.SCALE) for a, b in fresh]
    if any(
        not a.equal(b)
        for x, y in zip(params, restored, strict=True)
        for a, b in zip(x, y, strict=True)
    ):
        raise ValueError("Effective factors changed")
    return restored


def label(sites):
    return ",".join(map(str, sites)) or "none"


def contrasts(sites):
    return [tuple(p) for n in (0, 1, 2) for p in itertools.combinations(sites, n)]


def select(sites, stats):
    if (
        len(sites) != 4
        or sorted(set(sites)) != sites
        or set(stats) != {label(t) for t in contrasts(sites)}
    ):
        raise ValueError("Incomplete pair search")

    # One score per exhibit. The weakest action in either order sets the margin.
    def value(t):
        return mean(stats[label(t)]["margin"])

    if any(
        len(r["margin"]) != 12
        or not all(map(math.isfinite, r["margin"]))
        or not 0 <= r["hits"] <= 12
        for r in stats.values()
    ):
        raise ValueError("Invalid training scores")
    pairs = list(itertools.combinations(sites, 2))

    def predicted(t):
        return sum(value((i,)) for i in t) - value(())

    best = max(pairs, key=value)
    naive = max(pairs, key=predicted)
    return {
        "chosen": list(best),
        "other": sorted(set(sites) - set(best)),
        "additive": list(naive),
        "wanted": predicted(best),
        "actual": value(best),
        "single_pair": value(naive),
    }


def score(logits, labels, tokens):
    import torch

    if logits.ndim != 2 or len(logits) != 48 or len(labels) != 48:
        raise ValueError("Wrong decision batch")
    good = torch.zeros_like(logits, dtype=torch.bool)
    for i, k in enumerate(labels):
        good[i, list(tokens[k])] = True
    right = logits.masked_fill(~good, -torch.inf).amax(1)
    wrong = logits.masked_fill(good, -torch.inf).amax(1)
    margins = (right - wrong).view(12, 4).amin(1)
    top = good.gather(1, logits.argmax(1, keepdim=True)).view(12, 4)
    return {"margin": margins.tolist(), "hits": int(top.all(1).sum())}


def experiment(engine, g, cfg):
    import torch

    kind = cfg["kind"]
    parent, full = sources(g, cfg, "cuda")
    sites = cfg["sites"]
    trimmed, costs, ids = donors(parent, sites)
    prompts, labels = examples()
    batches = [f.h.c.batch(engine.tok, prompts[i : i + 24]) for i in (0, 24)]
    tokens = {
        k: {engine.tok.encode(x + k, add_special_tokens=False)[0] for x in ("", " ")}
        for k in sorted(set(labels))
    }
    if tokens["WEB"] != set(f.h.WEB) or len(set.union(*tokens.values())) != sum(
        map(len, tokens.values())
    ):
        raise ValueError("Ambiguous action encoding")

    def measure():
        return torch.cat([o.s.n.base.s.last(engine, b) for b in batches])

    def evaluate(params):
        with d.install(engine, params):
            return measure()

    def summary(logits):
        return score(logits, labels, tokens)

    base = measure()
    reference = evaluate(parent)
    stats = {}
    for combo in contrasts(sites):
        result = summary(evaluate(mix(trimmed, full, combo)))
        stats[label(combo)] = result
        print(kind, combo, result["hits"], round(mean(result["margin"]), 3), flush=True)
    rule = select(sites, stats)
    data = {
        "costs": costs,
        "donors": ids,
        "scan": stats,
        "selection": rule,
        "parent": summary(reference),
        "edits": {},
    }
    for k, selection in zip(
        arms(kind), (sites, [], rule["chosen"], rule["other"]), strict=True
    ):
        packed = k.endswith("-packed")
        params = mix(parent if packed else trimmed, full, selection)
        expected = evaluate(params)
        if not packed and summary(expected) != stats[label(selection)]:
            raise ValueError("Selection did not repeat")
        path = f.path(k)
        restored = save(g, path, params)
        if not torch.equal(expected, evaluate(restored)) or not torch.equal(
            base, measure()
        ):
            raise ValueError("Export or rollback mismatch")
        data["edits"][k] = {
            "bytes": path.stat().st_size,
            "sha256": checksum(path),
            "layers": selection,
            "ranks": [a.shape[0] for a, b in restored],
            "score": summary(expected),
        }
        print(k, selection, path.stat().st_size, flush=True)
    if not torch.equal(reference, evaluate(parent)):
        raise ValueError("Parent did not replay")
    return data


def validate(cfg, data):
    sites = cfg["sites"]
    edits = data["edits"]
    keys = arms(cfg["kind"])
    costs = data["costs"]
    if (
        len(costs) != f.h.m.N
        or [i for i, x in enumerate(costs) if x is None] != sites
        or not all(math.isfinite(x) and x > 0 for x in costs if x is not None)
    ):
        raise ValueError("Invalid rank cost")
    ids = sorted(
        sorted(
            (i for i, x in enumerate(costs) if x is not None), key=costs.__getitem__
        )[:COUNT]
    )
    rule = select(sites, data["scan"])
    if (
        ids != data["donors"]
        or rule != data["selection"]
        or set(edits) != set(keys)
        or len({e["sha256"] for e in edits.values()}) != len(keys)
    ):
        raise ValueError("Selection changed")
    for k, active in zip(keys, (sites, [], rule["chosen"], rule["other"]), strict=True):
        item = edits[k]
        packed = k == keys[0]
        ranks = [
            o.RANK if i in active else SMALL if not packed and i in ids else d.RANK
            for i in range(f.h.m.N)
        ]
        size = cfg["sizes"][1] + 2 * (cfg["width"] + d.HIDDEN) * (
            sum(ranks) - len(ranks) * d.RANK
        )
        if (
            item["layers"] != active
            or item["ranks"] != ranks
            or item["bytes"] != size
            or item["bytes"] != f.path(k).stat().st_size
            or item["sha256"] != checksum(f.path(k))
            or not packed
            and item["score"] != data["scan"][label(active)]
        ):
            raise ValueError("Invalid exported rank allocation")
    for q in (data["parent"], edits[keys[0]]["score"]):
        if (
            len(q["margin"]) != 12
            or not all(map(math.isfinite, q["margin"]))
            or not 0 <= q["hits"] <= 12
        ):
            raise ValueError("Invalid replay")


def run(kind):
    import torch

    cfg = config(kind)
    torch.set_num_threads(2)
    with o.s.card_focus.deployed(f.MODELS[kind]) as (engine, g), torch.no_grad():
        if checksum(f.model(arms(kind)[0])) != cfg["base"]:
            raise ValueError("Changed base")
        data = experiment(engine, g, cfg)
    validate(cfg, data)
    if cfg != config(kind):
        raise ValueError("Changed training data or weights")
    write(marker(kind), {"config": cfg, "data": data, "digest": digest(data)})


def checked(kind):
    doc = read(marker(kind))
    if doc["config"] != config(kind) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Stale joint selection")
    validate(doc["config"], doc["data"])
    return doc["data"]


def job(kind):
    from campaign import Work

    return Work(
        "order-pair-" + kind,
        marker(kind),
        ("./torch-run", "order_pair.py", kind),
        (o.marker(kind),),
    )


def report():
    selection = []
    lines = []
    for kind in f.MODELS:
        if not marker(kind).exists():
            continue
        data = checked(kind)
        cfg = config(kind)
        rule = data["selection"]
        selection.append(
            row(
                kind.title(),
                label(data["donors"]),
                label(rule["additive"]),
                f"{rule['single_pair']:+.3f}",
                label(rule["chosen"]),
                f"{rule['wanted']:+.3f}",
                f"{rule['actual']:+.3f}",
            )
        )
        for k, item in data["edits"].items():
            n = sum(item["ranks"]) * (cfg["width"] + d.HIDDEN)
            size = f.model(k).stat().st_size + item["bytes"]
            lines.append(
                row(
                    f.FILES[k],
                    label(item["layers"]) if item["layers"] else "–",
                    f"{n:,}",
                    f"{cfg['baseline'] + n:,}",
                    f"{size:,}",
                    f"{item['bytes'] - cfg['sizes'][1]:+,}",
                    item["score"]["hits"],
                )
            )
    if not lines:
        return []
    return [
        "### Does selecting two layers together change the allocation?",
        "",
        "The [fixed-size experiment](ACTIVATIONS.md#can-two-layers-share-the-original-adapter-budget) measures every pair of four candidate updates after the same six rank cuts. The single-layer rule adds two separate margin gains. Its measured column tests that pair together. For the jointly selected pair we show its prediction by addition and its measured margin. The score averages each exhibit's weakest correct action margin over two card orders and two evidence states. These are training comparisons.",
        "",
        "| Student | Six cuts | Single-layer rule | Measured | Joint rule | Predicted | Measured |",
        "|---|---|---|---:|---|---:|---:|",
        *selection,
        "",
        "Extra bytes are relative to the original rank-eight adapter. The unpadded version keeps all four changes and makes no cuts. Both chosen and complementary pairs use the saved components. Correct requires all four first actions for an exhibit. The separate catalog trials run each actual file and check every call and answer.",
        "",
        "| Adapter | Added layers | Adapter parameters | Total parameters | File bytes | Extra bytes | Correct /12 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=f.MODELS)
    run(parser.parse_args().kind)
