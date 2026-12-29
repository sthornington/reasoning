"""Predict equal-byte combinations from reversible MLP interventions at both ends."""

import itertools
import math
import random
from collections import defaultdict
from statistics import fmean

import rule_handoff_files as old
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

h, b, m, q = old.h, old.b, old.m, old.q
ROOT = old.ROOT / "mix"
DONE = ROOT / "effects.json"
SEED = 419037
ENDS = {"depth": old.FIXED, "half": old.HALF}
COUNTS = {"depth": 12, "half": 1440}
WIDE = "during"
PATHS = {
    "Card": ("missing", "found", "both"),
    "Web": ("supplied", "measured"),
    "Other": ("unrelated", "found-other", "replaced"),
    "Mismatch": ("mismatch", "corrected"),
    "Relevant": ("applicable", "enough"),
    "Reading": ("reading",),
}
SIZES = {
    "product": 32,
    **dict.fromkeys(m.turns.KINDS, 12),
    **dict.fromkeys(b.SKILLS[2:], 8),
}
SKILLS = ("Products", *PATHS, *b.SKILLS[2:])
PROBES = ("product", "missing")


def job():
    from campaign import Work

    return Work(
        "rule-width-mix", DONE, ("./torch-run", "rule_width_mix.py"), (old.DONE,)
    )


def config():
    return {
        "version": 1,
        "source": read(old.DONE)["digest"],
        "inputs": old.r.PIN,
        "seed": SEED,
        "batch": m.BATCH,
    }


def different(x, y):
    return [i for i, (a, c) in enumerate(zip(x, y, strict=True)) if a != c]


def flip(x, y, sites):
    v = x.copy()
    for i in sites:
        v[i] = y[i]
    return v


def layouts(x, y, adapted):
    """All assignments preserving the histogram of widths within each stratum."""
    bins = defaultdict(list)
    for i in different(x, y):
        a, c = sorted((x[i], y[i]))
        if a != 0 or c not in (9, 18):
            raise ValueError("Incompatible endpoint widths")
        bins[(c, i in adapted)].append(i)
    pool = []
    for sites in bins.values():
        n = sum(x[i] == 0 for i in sites)
        if 2 * n != len(sites):
            raise ValueError("Unbalanced site group")
        pool.append(list(itertools.combinations(sites, n)))
    out = []
    for chosen in itertools.product(*pool):
        keep = set(itertools.chain.from_iterable(chosen))
        trial = x.copy()
        for i in different(x, y):
            trial[i] = 0 if i in keep else max(x[i], y[i])
        if trial != x and trial != y:
            out.append(trial)
    return sorted(out)


def group(rows):
    """Take the minimum gap over both products or all required actions."""

    def join(part):
        return [min(x[0] for x in part), all(x[1] for x in part)]

    p = rows["product"]
    groups = {"Products": [join(p[i : i + 2]) for i in range(0, len(p), 2)]}
    for name, keys in PATHS.items():
        groups[name] = [join(g) for g in zip(*(rows[k] for k in keys), strict=True)]
    groups.update({k: rows[k] for k in b.SKILLS[2:]})
    return groups


def score(groups, reference):
    """Give each skill equal influence, independent of its number of cases."""
    retained = []
    solved = []
    margins = []
    for name, rows in groups.items():
        targets = [i for i, (_, ok) in enumerate(reference[name]) if ok]
        if targets:
            retained.append(sum(rows[i][1] for i in targets) / len(targets))
        solved.append(sum(v[1] for v in rows) / len(rows))
        margins.append(fmean(v[0] for v in rows))
    if not retained or groups.keys() != reference.keys():
        raise ValueError("No reference decisions")
    return [min(retained), fmean(retained), fmean(solved), fmean(margins)]


def predict(start, end, singles, back):
    """Build an additive predictor, sharing the nonlinear remainder over sites."""
    if not singles or singles.keys() != back.keys():
        raise ValueError("Missing reverse intervention")
    ids = list(singles)
    columns = {}
    for k, values in start.items():
        for j, (a, _) in enumerate(values):
            z = end[k][j][0]
            effects = {
                i: (singles[i][k][j][0] - a + z - back[i][k][j][0]) / 2 for i in ids
            }
            residual = (z - a - sum(effects.values())) / len(ids)
            columns[k, j] = {i: v + residual for i, v in effects.items()}

    def apply(changes):
        if len(set(changes)) != len(changes) or not set(changes) <= set(ids):
            raise ValueError("Unknown or repeated layer")
        result = {}
        for k, values in start.items():
            rows = []
            for j, (a, _) in enumerate(values):
                effects = columns[k, j]
                gap = a + sum(effects[i] for i in changes)
                rows.append([gap, gap > 0])
            result[k] = rows
        return result

    return apply


def select(x, y, trial, wide, size):
    pool = layouts(x, y, old.r.a.SITES)
    if len(pool) + 2 != COUNTS[size]:
        raise ValueError("Changed search space")
    start, end = trial
    model = predict(start["base"], end["base"], start["changes"], end["changes"])
    reference = group(wide)

    def estimate(v):
        return model(list(map(str, different(x, v))))

    def rank(v):
        return score(group(estimate(v)), reference)

    best = max(pool, key=rank)
    distance = len(different(x, best))
    controls = [v for v in pool if v != best and len(different(x, v)) == distance]
    other = random.Random(SEED).choice(controls)
    return {
        label: {"layout": v, "predicted": estimate(v)}
        for label, v in zip(("ranked", "random"), (best, other), strict=True)
    }


def prepare(engine):
    panels = m.inputs(engine.tok)
    if digest(panels) != old.r.PIN:
        raise ValueError("Changed lessons")
    for split in panels.values():
        if {k: len(v) for k, v in split.items()} != SIZES:
            raise ValueError("Wrong task coverage")
    return panels


def batches(engine, split):
    for key in SIZES:
        items = split[key]
        for j in range(0, len(items), m.BATCH):
            yield key, j, q.pack(engine, items[j : j + m.BATCH])


def margins(logits, batch):
    import torch

    idx, _, labels = batch[1]
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite predictions")
    first = logits.argmax(1) == labels
    good = logits.gather(1, labels[:, None]).squeeze(1)
    logits.scatter_(1, labels[:, None], -torch.inf)
    gap = good - logits.amax(1)
    n = len(batch[0])
    worst = gap.new_full((n,), torch.inf).scatter_reduce_(0, idx, gap, "amin")
    missed = idx.new_zeros(n).scatter_add_(0, idx, (~first).long())
    if not torch.isfinite(worst).all() or not torch.equal(
        labels[idx.bincount().cumsum(0) - 1], labels.new_full((n,), 2)
    ):
        raise ValueError("Incomplete answer")
    return [
        [v, ok] for v, ok in zip(worst.tolist(), missed.eq(0).tolist(), strict=True)
    ]


def measure(engine, split):
    out = {k: [] for k in SIZES}
    for k, _, batch in batches(engine, split):
        out[k].extend(margins(q.forward(engine, batch), batch))
    return out


def patch(choice):
    """Evaluate the other projection on the recipient's own normalized state."""
    import torch.nn.functional as F

    (gate, up, down), adapter = choice

    def intervene(module, args, result):
        x = args[0]
        features = module.act_fn(F.linear(x, gate)) * F.linear(x, up)
        output = F.linear(features, down)
        if adapter is not None:
            output = output + q.fit.down_lora.adapter(features, *adapter)
        if output.shape != result.shape or result.dtype != output.dtype:
            raise ValueError("Activation mismatch")
        return output

    return intervene


def scan(engine, split, book, x, y):
    body = q.core.backbone_of(engine)
    sites = different(x, y)
    base = {k: [] for k in SIZES}
    changes = {str(i): {k: [] for k in SIZES} for i in sites}

    def evaluate(hid, batch):
        return margins(engine.model.lm_head(hid).float(), batch)

    for k, j, batch in batches(engine, split):
        pos = tuple(batch[1][:2])
        with b.change(engine, book, x):
            cache, hid = h.replay.trace(body, (batch[0], pos))
            initial = evaluate(hid, batch)
            base[k].extend(initial)
            for i in sites:
                hook = patch(book[i][y[i]])
                with body.layers[i].mlp.register_forward_hook(hook):
                    changed = h.replay.suffix(body, cache, pos, i)
                changes[str(i)][k].extend(evaluate(changed, batch))
            if margins(q.forward(engine, batch), batch) != initial:
                raise ValueError("Activation rollback failed")
            del cache
        if k in PROBES and j == 0:
            for i in sites:
                with b.change(engine, book, flip(x, y, [i])):
                    if margins(q.forward(engine, batch), batch) != changes[str(i)][k]:
                        raise ValueError("Intervention and physical swap disagree")
        if j == 0:
            print("Verified", k, len(sites), "single changes", flush=True)
    return {"base": base, "changes": changes}


def validate(rows):
    if set(rows) != set(SIZES):
        raise ValueError("Changed skills")
    for k, n in SIZES.items():
        if len(rows[k]) != n or not all(
            math.isfinite(v) and type(ok) is bool and (v == 0 or ok == (v > 0))
            for v, ok in rows[k]
        ):
            raise ValueError("Invalid response gap")


def validate_scan(trial, sites):
    if set(trial["changes"]) != set(map(str, sites)):
        raise ValueError("Missing projection")
    validate(trial["base"])
    for v in trial["changes"].values():
        validate(v)


def checked(path=None):
    doc = read(path or DONE)
    data = doc["data"]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or set(data) != {WIDE, *ENDS}
    ):
        raise ValueError("Changed input")
    plans = old.records()["layouts"]
    validate(data[WIDE])
    for size, ends in ENDS.items():
        x, y = (plans[k] for k in ends)
        trial = data[size]["scans"]
        if len(trial) != 2:
            raise ValueError("Missing endpoint")
        for v in trial:
            validate_scan(v, different(x, y))
        chosen = select(x, y, trial, data[WIDE], size)
        if data[size]["chosen"] != chosen:
            raise ValueError("Changed choice")
    return data


def load_model():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(old.r.a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    return gg, src, sha, engine


def endpoint(engine, split, book, plans, first, other, cfg, reference):
    """Reuse only complete, verified endpoints after an interrupted survey."""
    target = ROOT / (first + "-effects.json")
    inputs = digest([cfg, first, other, reference])
    x, y = plans[first], plans[other]
    if not target.exists():
        print("Measuring", first, flush=True)
        rows = scan(engine, split, book, x, y)
        validate_scan(rows, different(x, y))
        if q.m.base.fingerprint(engine.model) != reference:
            raise ValueError("Persistent weight change")
        write(target, {"inputs": inputs, "digest": digest(rows), "trial": rows})
    doc = read(target)
    if doc["inputs"] != inputs or doc["digest"] != digest(doc["trial"]):
        raise ValueError("Stale projection cache")
    validate_scan(doc["trial"], different(x, y))
    return doc["trial"]


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = old.r.SOURCE.checked()
    plans = old.checked()["layouts"]
    gg, src, sha, engine = load_model()
    reference = q.m.base.fingerprint(engine.model)
    split = prepare(engine)["selection"]
    data = {}
    with torch.no_grad():
        book = h.copies(engine, gg, source, all_masks=True)

        def wide():
            with b.change(engine, book, [0] * h.DEPTH):
                return measure(engine, split)

        data[WIDE] = wide()
        for size, (a, c) in ENDS.items():
            trial = [
                endpoint(engine, split, book, plans, i, j, cfg, reference)
                for i, j in ((a, c), (c, a))
            ]
            chosen = select(plans[a], plans[c], trial, data[WIDE], size)
            data[size] = {"scans": trial, "chosen": chosen}
            print("Frozen prediction and random control", size, flush=True)
        if wide() != data[WIDE]:
            raise ValueError("Original responses changed")
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != reference
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified single-site interventions at both budgets", flush=True)


if __name__ == "__main__":
    run()
