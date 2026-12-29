"""Locate, intervene on and export the response to a missing reference card."""

import math
from contextlib import ExitStack
from statistics import fmean

import rule_tool_center as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

old, m, q, b = c.old, c.m, c.q, c.b
ROOT = c.ROOT / "contrast"
DONE = ROOT / "files.json"
PARENT = c.PARENT
ARMS = ("contrast-site", "contrast-reverse", "contrast-last")
reset = "contrast-restored"
CONTROLS = {
    k: (PARENT, c.mix.WIDE, c.ARMS[0], *(other for other in ARMS if other != k))
    for k in ARMS
}
TARGET = 4.0
CAP = 0.25
PANELS = ("Check", "Reworded", "Third", "Fourth")
SIGNS = (1, -1, 1, -1, 1)


def job():
    from campaign import Work

    return Work(
        "rule-card-contrast",
        DONE,
        ("./torch-run", "rule_card_contrast.py"),
        (old.DONE, c.DONE),
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Invalid card contrast")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return old.model(PARENT)


def config():
    return {
        "version": 1,
        "parent": read(old.DONE)["digest"],
        "center": read(c.DONE)["digest"],
        "material": digest(m.turns.material()),
        "pin": old.r.PIN,
        "batch": m.BATCH,
        "target": TARGET,
        "cap": CAP,
        "ridge": c.RIDGE,
    }


def candidates(layout):
    sites = tuple(i for i in old.r.a.SITES if layout[i] == 0)
    if len(sites) < 2 or sites[-1] != c.SITE:
        raise ValueError("No matched sites")
    return sites


def inputs(tok):
    first, rest = m.turns.encode(tok, m.turns.material())
    n = len(m.turns.KINDS)

    def extract(rows, style, count):
        groups = [rows[j : j + 4] for j in range(n * style, len(rows), n * count)]
        if len(groups) != 12 or any(
            [k for k, _, _ in g] != list(m.turns.KINDS[:4]) for g in groups
        ):
            raise ValueError("Unmatched openings")
        return [(p, y[:1]) for g in groups for _, p, y in g]

    all_sets = {
        "Select": extract(first, 0, 2),
        "Rank": extract(first, 1, 2),
        **{k: extract(rest, j, 4) for j, k in enumerate(PANELS)},
    }
    if len({tuple(p) for panel in all_sets.values() for p, y in panel}) != 288:
        raise ValueError("Repeated prompt")
    if any(all_sets[k] != rows for k, rows in c.h.inputs(tok).items()):
        raise ValueError("Changed contrast panel")
    return all_sets


def positions(key, rows, labels):
    import torch

    ends = rows.bincount().cumsum(0) - 1
    starts = torch.cat((ends.new_zeros(1), ends[:-1] + 1))
    if not (labels[ends] == 2).all() or not (starts < ends).all():
        raise ValueError("Incomplete responses")
    sign = dict(zip(m.turns.KINDS[:5], SIGNS, strict=True)).get(key, 0)
    if sign and not (labels[starts] == (m.c.FACT if sign == 1 else m.c.WEB)).all():
        raise ValueError("Changed teacher action")
    idx = torch.cat((starts, ends))
    return idx, [sign] * len(starts) + [0] * len(ends)


def fit_rows(engine, train, sites):
    """Solve on each site's input, using the same 60 signed and 380 protected states."""
    import torch

    xs = {i: [] for i in sites}
    targets = []
    body = q.core.backbone_of(engine)
    for k, _, (tokens, (rows, cols, labels)) in c.mix.batches(engine, train):
        idx, y = positions(k, rows, labels)
        targets.extend(y)
        pos = rows[idx], cols[idx]
        with ExitStack() as stack:
            for i in sites:

                def take(module, args, i=i, pos=pos):
                    xs[i].append(args[0][pos])

                stack.enter_context(
                    body.layers[i].mlp.down_proj.register_forward_pre_hook(take)
                )
            c.h.replay.forward(body, (tokens, pos))
    if (targets.count(1), targets.count(-1), targets.count(0)) != (36, 24, 380):
        raise ValueError("Changed signed fit")
    result = {}
    for i in sites:
        x = torch.cat(xs.pop(i))
        y = x.new_tensor(targets, dtype=torch.float32)
        result[i] = c.solve(
            x, x[:0], [[v] for v in targets], torch.ones_like(y), y.new_ones(1)
        )[0].half()
    return result


def displacement(gradient, norm):
    import torch

    strength = gradient.norm()
    if not 0 < strength < math.inf or not 0 < norm < math.inf:
        raise ValueError("Inactive gradient")
    distance = min(TARGET / float(strength), CAP * norm)
    direction = gradient * (distance / strength)
    stored = direction.half()
    if not torch.isfinite(stored).all() or stored.float().norm() <= 0:
        raise ValueError("Invalid displacement")
    return stored, float(torch.dot(gradient, stored.float()))


def directions(engine, items, sites):
    """Estimate the gradient at the same decision point before making any edit."""
    import torch

    body = q.core.backbone_of(engine)
    accum = {i: 0.0 for i in sites}
    norms = {i: 0.0 for i in sites}
    with torch.enable_grad():
        for batch in c.opening_batches(engine, items):
            rows, cols, _ = batch[1]
            ix = rows, cols
            deltas = {}
            with ExitStack() as stack:
                for i in sites:

                    def capture(module, args, out, i=i, ix=ix, deltas=deltas):
                        point = out[ix]
                        norms[i] += point.detach().float().norm(dim=1).sum()
                        delta = torch.zeros_like(point, requires_grad=True)
                        deltas[i] = delta
                        changed = out.clone()
                        changed[ix] = point + delta
                        return changed

                    stack.enter_context(
                        body.layers[i].mlp.down_proj.register_forward_hook(capture)
                    )
                value = m.c.margin(engine, batch).sum()
            if tuple(deltas) != sites:
                raise ValueError("Incorrect gradient coverage")
            for i, g in zip(
                sites, torch.autograd.grad(value, tuple(deltas.values())), strict=True
            ):
                accum[i] += g.float().sum(0)
    return {
        i: displacement(accum[i] / len(items), float(norms[i] / len(items)))
        for i in sites
    }


def intervention(engine, items, site, a, w):
    """At opening only. The independent export also changes earlier positions."""
    import torch.nn.functional as F

    layer = q.core.backbone_of(engine).layers[site].mlp.down_proj
    rows = []
    for batch in c.opening_batches(engine, items):
        ids, cols, gold = batch[1]
        ix = ids, cols

        def patch(module, args, out, ix=ix):
            v = F.linear(args[0][ix], a[None].to(args[0]))
            changed = out.clone()
            changed[ix] += v * w.to(v)
            return changed

        with layer.register_forward_hook(patch):
            rows += c.metric(q.forward(engine, batch), gold)
    c.check_rows(rows)
    return rows


def hits(rows):
    c.check_rows(rows)
    return {i for i, r in enumerate(rows) if r[-1]}


def complete(rows):
    good = hits(rows)
    return {j for j in range(12) if set(range(j * 4, j * 4 + 4)) <= good}


def score(before, rows):
    good = hits(rows)
    lost = hits(before) - good
    return (
        -sum(i % 2 == 0 for i in lost),
        len(complete(rows)),
        len(good),
        fmean(r[1] for r in rows),
    )


def choose(before, screen, sites):
    if set(screen) != set(map(str, sites)) or sites[-1] != c.SITE:
        raise ValueError("Missing or mismatched sites")
    return max(sites[:-1], key=lambda i: (score(before, screen[str(i)]["rows"]), -i))


def validate(data, parent):
    sites = candidates(parent["layouts"][PARENT])
    before = data["before"]
    if set(before) != {"Rank", *PANELS} or set(data["files"]) != set(ARMS):
        raise ValueError("Incomplete study")
    for rows in before.values():
        c.check_rows(rows)
    base = parent["files"][PARENT]
    if any(before[k] != base["tests"]["actions"][k] for k in PANELS[:2]):
        raise ValueError("Unedited predictions changed")
    site = choose(before["Rank"], data["screen"], sites)
    if site != data["selected"]:
        raise ValueError("Revised selection")
    for entry in data["screen"].values():
        if (
            not 0 < entry["predicted"] <= TARGET * 1.01
            or not 0 < entry["norm"] < math.inf
        ):
            raise ValueError("Invalid correction strength")
        c.check_rows(entry["rows"])
    sizes = set()
    for name, v in data["files"].items():
        expected = c.SITE if name == ARMS[-1] else site
        extra = base["widths"][expected] + q.m.HIDDEN
        if (
            v["site"] != expected
            or v["parameters"] != base["parameters"] + extra
            or v["model"] != base["model"]
            or v["widths"] != base["widths"]
            or v["adapter"] != path(name).stat().st_size
            or not 0 <= v["adapter"] - base["adapter"] - extra * 2 < 256
            or v["bytes"] != v["adapter"] + model(name).stat().st_size
        ):
            raise ValueError("Unmatched model or cost")
        sizes.add(v["bytes"])
        for key in ("activation", "weight"):
            if set(v[key]) != set(PANELS):
                raise ValueError("Incomplete evaluations")
            for rows in v[key].values():
                c.check_rows(rows)
    if len(sizes) != 1 or len({v["sha256"] for v in data["files"].values()}) != len(
        ARMS
    ):
        raise ValueError("Non-distinct or unequal files")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed contrast study")
    validate(data, old.records())
    return data


def checked(file=None):
    data = records(file)
    if checksum(model(ARMS[0])) != data["files"][ARMS[0]]["model"] or any(
        checksum(path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Corrupted export")
    return data


def deploy(engine, gg, book, layout, base, panels, hold, i, a, w, adapter, file):
    """Measure an activation edit and compare the assembled and reloaded weights."""
    params = [book[j][layout[j]][1] for j in old.r.a.SITES]
    with b.change(engine, book, layout):
        act = {k: intervention(engine, rows, i, a, w) for k, rows in panels.items()}
    stored = c.extend(params, a, w, site=i)
    with b.change(engine, c.assemble(book, layout, stored), layout):
        weight = c.measure(engine, panels)
    saved = q.fit.down_lora.export(gg, adapter, stored, layers=old.r.a.SITES, alpha=0)
    packed = q.m.base.decode(gg, file, base["model"])
    with b.f.apply(engine, packed, c.effective(saved), sites=old.r.a.SITES):
        if c.measure(engine, panels) != weight:
            raise ValueError("Reload changed decisions")
    with b.change(engine, book, layout):
        if c.measure(engine, panels) != hold:
            raise ValueError("Rollback failed")
    size = adapter.stat().st_size
    return {
        "site": i,
        "parameters": base["parameters"] + a.numel() + w.numel(),
        "model": base["model"],
        "widths": base["widths"],
        "adapter": size,
        "bytes": base["bytes"] - base["adapter"] + size,
        "sha256": checksum(adapter),
        "activation": act,
        "weight": weight,
    }


def study(engine, gg, parent, source):
    groups = inputs(engine.tok)
    train = c.mix.prepare(engine)["selection"]
    if m.openings(train) != groups["Select"]:
        raise ValueError("Incorrect fit split")
    layout = parent["layouts"][PARENT]
    sites = candidates(layout)
    book = c.h.copies(engine, gg, source, all_masks=True)
    with b.change(engine, book, layout):
        fit = fit_rows(engine, train, sites)
        dirs = directions(engine, groups["Select"], sites)
        rank = {"Rank": groups["Rank"]}
        before = c.measure(engine, rank)
        screen = {}
        for i in sites:
            d, pred = dirs[i]
            rows = intervention(engine, rank["Rank"], i, fit[i], d)
            screen[str(i)] = {
                "predicted": pred,
                "norm": float(d.float().norm() * fit[i].float().norm()),
                "rows": rows,
            }
            print("Rank intervention", i, score(before["Rank"], rows), flush=True)
        chosen = choose(before["Rank"], screen, sites)
        if before != c.measure(engine, rank):
            raise ValueError("Ranking intervention persisted")
        print("Frozen site", chosen, flush=True)
    panels = {k: groups[k] for k in PANELS}
    base = parent["files"][PARENT]
    with b.change(engine, book, layout):
        hold = c.measure(engine, panels)
        before.update(hold)
    data = {"before": before, "screen": screen, "selected": chosen, "files": {}}
    for name in ARMS:
        i = c.SITE if name == ARMS[-1] else chosen
        a, w = fit[i], dirs[i][0]
        if name == ARMS[1]:
            w = -w
        data["files"][name] = deploy(
            engine,
            gg,
            book,
            layout,
            base,
            panels,
            hold,
            i,
            a,
            w,
            path(name),
            model(name),
        )
        print("Verified deployment and rollback", name, flush=True)
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    parent = old.checked()
    source = old.r.SOURCE.checked()
    gg, src, sha, engine = c.mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, parent, source)
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Model or inputs changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified signed interventions and three equal-cost files", flush=True)


if __name__ == "__main__":
    run()
