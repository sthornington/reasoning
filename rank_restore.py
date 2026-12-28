"""Find causal contributions to ordering and transfer the site choices unchanged."""

import argparse
import itertools
import math
import re
from dataclasses import replace
from functools import lru_cache
from statistics import mean

import work_relearn as local
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

o, f = local.o, local.f
s = f.s
ROOT = f.ROOT / "rank-restore"
SEED = 803021
PAIRS = (8, 16)
PINNED = [
    "31040baa674d0472382627797687ce6dadcf3f5b19fd3fb0090173bce926fd8b",
    "624c2565f01dddbf5ca7de2f9f68b91c36c8267ffa8885fd0d38001254440bf3",
]
COUNT = 4
ROUTES = {
    "local": (local.PARENT, local.FULL),
    "copy": (o.PARENTS["cut"], o.TARGETS["cut"]),
    "wide": (o.PARENTS["intact"], o.TARGETS["intact"]),
}
TASKS = ("Write", "Read", "Immediate")


def route(key):
    if key not in f.RESTORE:
        raise ValueError("Unknown restored file")
    return key.split("-")[2]


def arms(name):
    if name not in ROUTES:
        raise ValueError("Unknown training path")
    return tuple(k for k in f.RESTORE if route(k) == name)


def marker(name):
    arms(name)
    return ROOT / name / "complete.json"


@lru_cache(maxsize=2)
def examples(repeat):
    """Two interventions on the same chain. Only the first uses changed clues."""
    level = 4 + int(repeat)
    rows = [
        q
        for q in s.lessons.panel(
            SEED + int(repeat), "fit", dict.fromkeys(s.lessons.KINDS, level)
        )
        if q.domain == "order"
    ]
    groups = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        x, y = a.answer, b.answer
        swapped = re.sub(
            r"\b[A-V]\b", lambda m, swap={x: y, y: x}: swap.get(m[0], m[0]), a.prompt
        )
        c = replace(a, prompt=swapped, answer=y)
        trio = [(q.prompt, s.lessons.calculate(q), q.answer) for q in (a, c, b)]
        chain, rank = trio[0][1].split(". Rank ")
        i = int(rank) - 1
        seq = chain.split(">")
        if (
            seq[i : i + 2] != [x, y]
            or x == y
            or trio[2][1] != chain + f". Rank {i + 2}"
            or trio[1][1]
            != ">".join(seq[:i] + [y, x] + seq[i + 2 :]) + ". Rank " + rank
        ):
            raise ValueError("Unmatched ordering contrasts")
        groups.extend(trio)
        if len(groups) == 3 * PAIRS[repeat]:
            break
    if len(groups) != 3 * PAIRS[repeat] or len({q for q, _, _ in groups}) != len(
        groups
    ):
        raise ValueError("Missing group")
    return tuple(groups)


def answered(a, b, work):
    """Native closure, followed only by tokens common to both answer strings."""
    x, one, left = a
    y, two, right = b
    j = next((i for i, (u, v) in enumerate(zip(left, right)) if u != v), None)
    if x == y or j is None or {left[j], right[j]} & {2, 34, 35}:
        raise ValueError("No answer contrast")
    return [
        (p + (w if work else []) + s.END[:1] + left[:j], u, v)
        for p, w, u, v in ((x, one, left[j], right[j]), (y, two, right[j], left[j]))
    ]


def encode(tok, repeat):
    raw = examples(repeat)
    items = s.lessons.encode(tok, raw)
    tasks = [[], [], []]
    for i in range(0, len(items), 3):
        a, c, b = items[i : i + 3]
        # A separator may merge with just one of the two possible next letters.
        # Force the shared prefix through '>' and compare single letters only.
        chain, rank = raw[i][1].split(". Rank ")
        common = ">".join(chain.split(">")[: int(rank) - 1]) + ">"
        prefix = tok.encode(common, add_special_tokens=False)
        letters = [raw[i][2], raw[i + 1][2]]
        (x,), (y,) = (tok.encode(t, add_special_tokens=False) for t in letters)
        if not all(
            tok.decode(prefix + [t]) == common + v and tok.decode(q[-1][:-1]) == " " + v
            for t, v, q in zip((x, y), letters, (a, b), strict=True)
        ):
            raise ValueError("Wrong letter or ambiguous prefix")
        tasks[0].extend([(a[0] + prefix, x, y), (c[0] + prefix, y, x)])
        tasks[1].extend(answered(a, b, True))
        tasks[2].extend(answered(a, b, False))
    if digest(tasks) != PINNED[repeat]:
        raise ValueError("Ordering tokens or alternatives changed")
    return tasks


def config(name):
    p, target = ROUTES[name]
    if f.model(p) != f.model(target) or f.family(p) != f.family(target):
        raise ValueError("Different checkpoint")
    return {
        "version": 1,
        "name": name,
        "parent": f.info(p)["sha256"],
        "target": f.info(target)["sha256"],
        "base": f.config(f.family(p))["base"],
        "width": f.config(f.family(p))["width"],
        "bytes": f.path(p).stat().st_size,
        "cases": digest((examples(False), examples(True), s.END[:1], s.lessons.DIRECT)),
        "seed": SEED,
        "tokens": PINNED,
        "count": COUNT,
        "fixed": None if name == "local" else checked("local")["selected"],
    }


def value(results):
    if len(results) != 2:
        raise ValueError("Use only writing and reading to select sites")
    return mean(mean(v["margin"]) for v in results)


def choose(scores):
    if len(scores) != f.h.m.N or not all(map(math.isfinite, scores)):
        raise ValueError("Incomplete causal map")
    return sorted(
        sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:COUNT]
    )


@lru_cache(maxsize=16)
def control(sizes, sites):
    if (
        len(sizes) != f.h.m.N
        or len(sites) != COUNT
        or len(set(sites)) != COUNT
        or not set(sites) <= set(range(len(sizes)))
        or any(not math.isfinite(x) or x <= 0 for x in sizes)
    ):
        raise ValueError("Invalid restoration sizes")
    logs = [math.log(x) for x in sizes]
    ref = sorted(logs[i] for i in sites)

    def cost(ids):
        return sum(
            (x - y) ** 2 for x, y in zip(ref, sorted(logs[i] for i in ids), strict=True)
        )

    return min(
        itertools.combinations((i for i in range(len(sizes)) if i not in sites), COUNT),
        key=cost,
    )


def norm_changes(source, target):
    import torch

    result = []
    for (a, b), (x, y) in zip(source, target, strict=True):
        if not torch.equal(b, y) or a.shape != x.shape or torch.equal(a, x):
            raise ValueError("Expected only input factors to change")
        result.append(
            math.sqrt(o.energy(a.double() - x.double(), b.double()))
            * s.d.ALPHA
            / s.d.RANK
        )
    return result


def restore(source, target, sites):
    if len(set(sites)) != len(sites) or not set(sites) <= set(range(len(source))):
        raise ValueError("Invalid sites")
    return [
        p if i in sites else t
        for i, (p, t) in enumerate(zip(source, target, strict=True))
    ]


def fit(engine, g, cfg):
    import torch

    name = cfg["name"]
    source, target = [
        f.r.b.load_adapter(g, f.path(k), cfg[which], cfg["width"])
        for k, which in zip(ROUTES[name], ("parent", "target"), strict=True)
    ]
    sizes = norm_changes(source, target)

    def evaluate(params, items):
        with s.d.install(engine, params):
            return s.predict(engine, items)

    data = {"sizes": sizes, "edits": {}}
    sites = cfg["fixed"]
    if sites is None:
        train = encode(engine.tok, False)[:2]
        baseline = s.summary(evaluate(target, train))
        scan = []
        for i in range(len(source)):
            scan.append(s.summary(evaluate(restore(source, target, [i]), train)))
            print(
                "Restored", i, round(value(scan[-1]) - value(baseline), 4), flush=True
            )
        sites = choose([value(x) - value(baseline) for x in scan])
        data["map"] = {"target": baseline, "scan": scan}
    data["selected"] = sites
    matched = list(control(tuple(sizes), tuple(sites)))
    print("Selected and matched layers", sites, matched, flush=True)
    test = encode(engine.tok, True)
    initial = s.predict(engine, test)
    before = evaluate(source, test)
    current = evaluate(target, test)
    data.update(parent=s.summary(before), target=s.summary(current))
    for k, ids in zip(arms(name), (sites, matched), strict=True):
        params = restore(source, target, ids)
        result = evaluate(params, test)
        output = f.path(k)
        reloaded = s.d.export(g, output, params)
        if not all(
            torch.equal(x, y)
            for a, b in zip(params, reloaded, strict=True)
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("Export changed factors")
        if not torch.equal(result, evaluate(reloaded, test)) or not torch.equal(
            initial, s.predict(engine, test)
        ):
            raise ValueError("Reload or rollback changed probe")
        data["edits"][k] = {
            "sha256": checksum(output),
            "bytes": output.stat().st_size,
            "layers": ids,
            "scores": s.summary(result),
        }
        print(k, ids, [r["both"] for r in s.summary(result)], flush=True)
    if not torch.equal(before, evaluate(source, test)) or not torch.equal(
        current, evaluate(target, test)
    ):
        raise ValueError("Original computation did not replay")
    return data


def validate(cfg, data):
    def scores(measures, repeat):
        n = PAIRS[repeat]
        if len(measures) != (3 if repeat else 2) or any(
            type(d["both"]) is not int
            or not 0 <= d["both"] <= n
            or len(d["margin"]) != n
            or not all(map(math.isfinite, d["margin"]))
            for d in measures
        ):
            raise ValueError("Missing paired decisions")

    name = cfg["name"]
    scores(data["parent"], True)
    scores(data["target"], True)
    if cfg["fixed"] is None:
        study = data["map"]
        scores(study["target"], False)
        for v in study["scan"]:
            scores(v, False)
        sites = choose([value(x) - value(study["target"]) for x in study["scan"]])
    else:
        if "map" in data:
            raise ValueError("Re-selected sites on another student")
        sites = cfg["fixed"]
    if sites != data["selected"] or set(data["edits"]) != set(arms(name)):
        raise ValueError("Wrong layer choice")
    matched = list(control(tuple(data["sizes"]), tuple(sites)))
    fingerprints = {cfg["parent"], cfg["target"]}
    for k, ids in zip(arms(name), (sites, matched), strict=True):
        item = data["edits"][k]
        scores(item["scores"], True)
        path = f.path(k)
        if (
            item["sha256"] != checksum(path)
            or item["bytes"] != cfg["bytes"]
            or item["bytes"] != path.stat().st_size
            or item["layers"] != ids
        ):
            raise ValueError("Incorrect restoration")
        fingerprints.add(item["sha256"])
    if len(fingerprints) != 4:
        raise ValueError("Repeated files")


def checked(name):
    doc = read(marker(name))
    if doc["config"] != config(name) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed study")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run(name):
    import torch

    cfg = config(name)
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    p = ROUTES[name][0]
    with s.card_focus.deployed(f.MODELS[f.family(p)]) as (engine, g), torch.no_grad():
        if checksum(f.model(p)) != cfg["base"]:
            raise ValueError("Wrong base")
        data = fit(engine, g, cfg)
    if cfg != config(name):
        raise ValueError("Study changed")
    validate(cfg, data)
    write(marker(name), {"config": cfg, "data": data, "digest": digest(data)})


def job(name):
    from campaign import Work

    return Work(
        "rank-restore-" + name,
        marker(name),
        ("./torch-run", "rank_restore.py", name),
        (f.receipt(ROUTES[name][1]), *((marker("local"),) if name != "local" else ())),
    )


def transfer_counts(ordering, teacher, parent, target, result):
    """Track exact restorations, including collateral damage outside ordering."""
    missing = (parent - target) & ordering
    return [
        len(missing & result),
        len(missing),
        len((result - target - parent) & ordering),
        len((target - result) & ordering),
        len((target - result) - ordering),
        len((target - result) & teacher),
        len(teacher - result),
    ]


def report(stats):
    runs = {name: checked(name) for name in ROUTES if marker(name).exists()}
    if not runs:
        return []
    study = runs["local"]["map"]
    base = value(study["target"])
    lines = [
        "### Can the same four layers restore ordering in different files?",
        "",
        "For the local 2.69B adapter we [restored one layer at a time](ACTIVATIONS.md#can-we-restore-ordering-without-undoing-the-rest-of-a-repair). Selection used eight training chains. Each score is the change in log odds of the right letter against its paired alternative, averaged over both directions. The four highest combined scores determine the layers for every file.",
        "",
        "| Layer | Write change | Read change | Mean change | Selected |",
        "|---:|---:|---:|---:|---|",
    ]
    for i, item in enumerate(study["scan"]):
        changes = [
            mean(a["margin"]) - mean(b["margin"])
            for a, b in zip(item, study["target"], strict=True)
        ]
        lines.append(
            row(
                i,
                *(f"{x:+.3f}" for x in changes),
                f"{value(item) - base:+.3f}",
                "Yes" if i in runs["local"]["selected"] else "",
            )
        )
    lines += [
        "",
        "For each file the size control uses four other layers chosen by the norms of their effective weight changes. Size is the combined Frobenius norm of the restored changes. Mismatch is the largest relative norm difference after pairing layers by size. Bytes include the deployed model and one adapter.",
        "",
        "| File | Restored layers | Size | Mismatch | Total bytes |",
        "|---|---|---:|---:|---:|",
    ]
    probes, deployments = [], []
    for name, record in runs.items():
        parent, target = ROUTES[name]

        def sizes(ids, record=record):
            return sorted(record["sizes"][i] for i in ids)

        reference = sizes(record["selected"])
        for k, item in record["edits"].items():
            actual = sizes(item["layers"])
            mismatch = max(
                abs(x / y - 1) for x, y in zip(actual, reference, strict=True)
            )
            lines.append(
                row(
                    f.FILES[k],
                    ", ".join(map(str, item["layers"])),
                    f"{math.hypot(*actual):.3f}",
                    f"{mismatch:.1%}",
                    f"{f.model(k).stat().st_size + item['bytes']:,}",
                )
            )
            if all(x in stats for x in ("teacher", parent, target, k)):
                gold = stats["teacher"]
                counts = transfer_counts(
                    set(gold[2]["order"]),
                    gold[0],
                    stats[parent][0],
                    stats[target][0],
                    stats[k][0],
                )
                deployments.append(row(f.FILES[k], *counts, len(stats[k][1])))
        for key, items in [
            (parent, record["parent"]),
            (target, record["target"]),
            *((k, d["scores"]) for k, d in record["edits"].items()),
        ]:
            probes.append(
                row(
                    f.FILES[key],
                    *(f"{mean(m['margin']):+.3f} / {m['both']}" for m in items),
                )
            )
    lines += [
        "",
        "The sixteen new seven-person chains give three probes. Write changes the clues and supplies the common start of the ordering. Read changes the requested rank and supplies the ordering. Immediate closes the work field before the answer without supplying an ordering. Each cell gives mean paired log odds and the number of pairs where both correct next tokens beat the entire vocabulary. These are assisted decisions.",
        "",
        "| File | Write /16 | Read /16 | Immediate /16 |",
        "|---|---:|---:|---:|",
        *probes,
        "",
    ]
    if deployments:
        lines += [
            "Autonomous results use the original 112 pairs and 24 games. Missed counts ordering pairs the original adapter solved and its repair lost. Regained counts exact recoveries. New counts ordering successes absent from both. Dropped compares with the repair before restoration. Teacher among dropped covers all families. Teacher lost is the total gap after restoration, counting each missed teacher success.",
            "",
            "| File | Regained | Missed | New | Order dropped | Other dropped | Teacher among dropped | Teacher lost | Games /24 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *deployments,
            "",
        ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ROUTES)
    run(parser.parse_args().name)
