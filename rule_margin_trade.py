"""Measure all 60 ways of restoring four layers at the same deployment cost."""

import itertools
import random
import sys
from statistics import fmean

import rule_margin_trace as t
import rule_margin_trace_report as audit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s, b, f, q, h, m, mix = t.s, t.b, t.f, t.q, t.h, t.m, t.mix
ROOT = t.ROOT / "trade"
DONE = ROOT / "trade.json"
PARENT = t.PATH
METHODS = ("restore", "drop", "joint", "random")
ARMS = tuple("tradeoff-" + k for k in METHODS)
reset = "tradeoff-restored"
CONTROLS = {
    k: (PARENT, s.PARENT, mix.WIDE, s.ARMS[1], *(a for a in ARMS if a != k))
    for k in ARMS
}
SEED = 279409
FAMILIES = ("product", "search", "reading", "logic", "riddle", "arithmetic", "ordering")


def job():
    from campaign import Work

    return Work(
        "rule-margin-trade", DONE, ("./torch-run", "rule_margin_trade.py"), (t.DONE,)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown budget trade")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def config():
    return {
        "version": 1,
        "trace": read(t.DONE)["digest"],
        "slope": read(s.DONE)["digest"],
        "batch": m.BATCH,
        "seed": SEED,
        "arms": list(ARMS),
        "families": list(FAMILIES),
    }


def pool(original):
    # All restorations finish with the partial group still out of the file.
    active = [i for i, removed in enumerate(original) if removed]
    pools = [
        list(
            itertools.combinations(
                [i for i in active if (i in b.anchor.SITES) == adapted], 2
            )
        )
        for adapted in (False, True)
    ]
    result = sorted(tuple(sorted(a + z)) for a, z in itertools.product(*pools))
    if len(result) != 60 or len(set(result)) != 60:
        raise ValueError("Unexpected layer options")
    return result


def payment(original, path_mask, signals):
    """Fix the same additional four cuts before inspecting any restoration."""
    mass = s.weights()
    candidates = {False: [], True: []}
    for i, (before, current, layer) in enumerate(
        zip(original, path_mask, signals, strict=True)
    ):
        if before:
            continue
        if len(current) != s.DROP or b.cut.COUNT - 1 not in current:
            raise ValueError("Wrong candidate layer")
        eligible = [j for j in range(b.cut.COUNT) if j not in current]
        matrix = [[pair[0][j] for j in eligible] for pair in layer]
        ids = s.minimum(matrix, mass)
        cost = sum(
            w * sum(row[j] for j in ids) ** 2
            for w, row in zip(mass, matrix, strict=True)
        )
        candidates[i in b.anchor.SITES].append((cost, i, [eligible[j] for j in ids]))
    return {str(i): v for group in candidates.values() for _, i, v in sorted(group)[:2]}


def charge(original, path_mask, pay):
    paid = [v.copy() for v in path_mask]
    sites = {int(i) for i in pay}
    if len(sites) != 4 or len(sites & set(b.anchor.SITES)) != 2:
        raise ValueError("Unequal adapter cost")
    for i in sites:
        ids = pay[str(i)]
        if original[i] or len(ids) != s.DROP:
            raise ValueError("Invalid payment")
        paid[i] = sorted(paid[i] + ids)
    f.validate_mask(
        paid, [len(row) + s.DROP * int(i in sites) for i, row in enumerate(path_mask)]
    )
    return paid


def layout(original, paid, sites):
    if tuple(sites) not in pool(original):
        raise ValueError("Unbalanced restoration")
    mask = mix.flip(paid, original, sites)
    f.validate_mask(mask, [len(v) for v in mask])
    return mask


def hits(rows):
    mix.validate(rows)
    _, searches = audit.successes(rows)
    pairs = f.g.paired(rows)
    result = {k: {i for skill, i in pairs if skill == k} for k in FAMILIES}
    result["search"] = searches
    result["reading"] = {i for i, (_, ok) in enumerate(rows["reading"]) if ok}
    return result


def score(reference, rows):
    now = hits(rows)
    if set(reference) != set(FAMILIES) or not all(reference.values()):
        raise ValueError("Every skill requires positive controls")
    retained = [len(reference[k] & now[k]) / len(reference[k]) for k in FAMILIES]
    return [min(retained), fmean(retained), sum(map(len, now.values()))]


def forecast(paid, reference, probes, sites, sign):
    """Apply the signed sum of isolated effects to the same measured payment."""
    out = {}
    for key, rows in paid.items():
        values = []
        for j, (margin, _) in enumerate(rows):
            shift = sum(probes[str(i)][key][j][2] - reference[key][j][0] for i in sites)
            predicted = margin + sign * shift
            values.append([predicted, predicted > 0])
        out[key] = values
    return out


def predict(original, paid, parent, trace):
    base = parent["selection"]["base"]
    prior = hits(base)
    current = parent["files"][PARENT]["tests"]["selection"]
    proposals = {}
    for key, ref, sign in (("restore", current, 1), ("drop", base, -1)):
        proposals[key] = [
            score(prior, forecast(paid, ref, trace[key], sites, sign))
            for sites in pool(original)
        ]
    return proposals


def winners(scores):
    if set(scores) != set(METHODS[:3]) or any(len(v) != 60 for v in scores.values()):
        raise ValueError("Missing layout predictions")
    return {
        **{k: max(range(len(v)), key=v.__getitem__) for k, v in scores.items()},
        "random": random.Random(SEED).randrange(60),
    }


def sources():
    parent = s.records()
    original = read(s.SOURCE.DONE)["data"]["original"]
    trace = t.records()["selection"]
    return original, parent, trace


def setup(original, parent):
    path_mask = parent["files"][PARENT]["mask"]
    pay = payment(original, path_mask, parent["selection"]["signals"])
    return pay, charge(original, path_mask, pay)


def validate(data, original, parent, trace):
    pay, paid = setup(original, parent)
    if pay != data["payment"] or len(data["observed"]) != 60:
        raise ValueError("Changed payment or layout count")
    mix.validate(data["paid"])
    expected = predict(original, data["paid"], parent, trace)
    prior = hits(parent["selection"]["base"])
    expected["joint"] = [score(prior, row) for row in data["observed"]]
    choices = winners(expected)
    if (
        expected != data["scores"]
        or choices != data["choices"]
        or set(data["files"]) != set(ARMS)
    ):
        raise ValueError("Recomputed choices disagree")
    ref = parent["files"][PARENT]
    repeats = {}
    for name, key in zip(ARMS, METHODS, strict=True):
        v = data["files"][name]
        option = choices[key]
        mask = layout(original, paid, pool(original)[option])
        if (
            mask != v["mask"]
            or v["widths"] != [(b.cut.COUNT - len(u)) * b.cut.BLOCK for u in mask]
            or any(v[k] != ref[k] for k in ("parameters", "bytes", "adapter"))
            or v["adapter"] != path(name).stat().st_size
            or v["bytes"] != v["adapter"] + model(name).stat().st_size
            or set(v["tests"]) != set(m.STAGES)
            or v["tests"]["selection"] != data["observed"][option]
        ):
            raise ValueError("Changed export, cost or selection result")
        mix.validate(v["tests"]["check"])
        if repeats.setdefault(option, v) != v:
            raise ValueError("Same layout produced different records")


def records(file=None):
    record = read(file or DONE)
    if record["config"] != config() or record["digest"] != digest(record["data"]):
        raise ValueError("Changed trade")
    validate(record["data"], *sources())
    return record["data"]


def checked(file=None):
    data = records(file)
    for k, v in data["files"].items():
        if checksum(model(k)) != v["model"] or checksum(path(k)) != v["sha256"]:
            raise ValueError("Altered trade model")
    return data


def experiment(gg, src, engine, original, parent, trace, cfg):
    pay, paid = setup(original, parent)
    options = pool(original)
    cuts = [len(v) for v in original]
    counts = [len(v) for v in paid]
    params = dict(
        zip(b.anchor.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
    old = f.book_for(full, cuts, original)
    cost = f.book_for(full, counts, paid)
    panels = mix.prepare(engine)
    train = panels["selection"]
    with b.change(engine, cost, counts):
        fixed = mix.measure(engine, train)
    scores = predict(original, fixed, parent, trace)
    print(
        "Frozen prediction indices",
        {k: max(range(60), key=v.__getitem__) for k, v in scores.items()},
        flush=True,
    )
    prior = hits(parent["selection"]["base"])

    def candidate(sites):
        return mix.flip(cost, old, sites), mix.flip(counts, cuts, sites)

    plan = digest([cfg, pay, fixed, scores, options])
    observed = []
    for i, sites in enumerate(options):
        file = ROOT / f"layout-{i:02d}.json"
        if file.exists():
            record = read(file)
            if record["plan"] != plan or record["digest"] != digest(record["rows"]):
                raise ValueError("Stale trial")
            rows = record["rows"]
            mix.validate(rows)
        else:
            with b.change(engine, *candidate(sites)):
                rows = mix.measure(engine, train)
            tmp = file.with_suffix(".pending.json")
            write(tmp, {"plan": plan, "rows": rows, "digest": digest(rows)})
            tmp.replace(file)
        observed.append(rows)
        print("Scored joint layout", i, score(prior, rows), flush=True)
    scores["joint"] = [score(prior, row) for row in observed]
    choices = winners(scores)
    print("Fixed before Check", choices, flush=True)
    data = {
        "payment": pay,
        "paid": fixed,
        "scores": scores,
        "observed": observed,
        "choices": choices,
        "files": {},
    }
    reader = gg.GGUFReader(str(src))
    source = m.narrow.config()

    def evaluate():
        return {k: mix.measure(engine, v) for k, v in panels.items()}

    for name, key in zip(ARMS, METHODS, strict=True):
        sites = options[choices[key]]
        mask = layout(original, paid, sites)
        current, widths = candidate(sites)
        spec = [{str(n): v} for n, v in zip(widths, mask, strict=True)]
        with b.change(engine, current, widths):
            results = evaluate()
        v = m.files.publish(
            sys.modules[__name__],
            gg,
            reader,
            engine,
            source,
            current,
            spec,
            name,
            widths,
            evaluate,
        )
        if v["tests"] != results or results["selection"] != observed[choices[key]]:
            raise ValueError("Replayed layout changed")
        data["files"][name] = {**v, "mask": mask}
    with b.change(engine, old, cuts):
        if evaluate() != {k: parent[k]["base"] for k in panels}:
            raise ValueError("Original file changed")
    with b.change(engine, full, [0] * h.DEPTH):
        if mix.measure(engine, panels["check"]) != read(s.SOURCE.DONE)["data"]["wide"]:
            raise ValueError("Wide rollback failed")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    s.checked()
    original, parent, trace = sources()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(gg, src, engine, original, parent, trace, cfg)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed study or base")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified sixty equal-cost layouts", flush=True)


if __name__ == "__main__":
    run()
