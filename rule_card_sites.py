"""Separate paired shifts from removing a local adapter, then program four factors."""

import math
from statistics import fmean

import rule_card_port as port
import rule_card_pull as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c, b, m, q, e, old = p.c, p.b, p.m, p.q, p.e, p.old
PARENT = p.PARENT
ROOT = p.ROOT / "sites"
DONE = ROOT / "sites.json"
ARMS = ("sites-signed", "sites-reverse", "sites-mixed")
reset = "sites-restored"
CONTROLS = {
    a: (PARENT, c.mix.WIDE, *p.ARMS[::2], *(k for k in ARMS if k != a)) for a in ARMS
}
GAINS = (1, 4, 16, 64)
CAP = 0.5
MODES = ("add", "subtract", "mute")
PROBES = ("Select", "Rank", "Check")
TARGET = frozenset(range(3, 48, 4))


def job():
    from campaign import Work

    return Work(
        "rule-card-sites", DONE, ("./torch-run", "rule_card_sites.py"), (p.DONE,)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown site repair")
    return ROOT / (name + ".gguf")


def model(name):
    path(name)
    return old.model(PARENT)


def config():
    return {
        "version": 1,
        "source": read(p.DONE)["digest"],
        "original": p.config(),
        "arms": list(ARMS),
        "cap": CAP,
        "gains": list(GAINS),
        "probes": list(PROBES),
    }


def margin(rows):
    c.check_rows(rows)
    return fmean(rows[i][1] for i in sorted(TARGET))


def effect(site):
    return (margin(site["add"]) - margin(site["subtract"])) / 2


def choose(sites):
    if set(sites) != set(map(str, p.SITES)):
        raise ValueError("Missing layer probes")
    values = {int(i): effect(data) for i, data in sites.items()}
    keys = sorted(values, key=lambda i: (-abs(values[i]), i))[:4]
    return [[i, 1 if values[i] >= 0 else -1] for i in keys]


def signs(chosen, arm):
    if (
        arm not in ARMS
        or len(chosen) != 4
        or len({i for i, _ in chosen}) != 4
        or any(i not in p.SITES or sign not in (-1, 1) for i, sign in chosen)
    ):
        raise ValueError("Invalid layer selection")
    return {
        i: s * (-1 if arm == ARMS[1] or (arm == ARMS[2] and j % 2) else 1)
        for j, (i, s) in enumerate(chosen)
    }


def select_gain(base, screen):
    if set(screen) != set(map(str, GAINS)):
        raise ValueError("Wrong gain search")
    original = e.hits(base)

    def rank(v):
        rows = screen[str(v)]
        hits = e.hits(rows)
        return (
            len(e.complete(rows)),
            -len(original - hits),
            len((hits - original) & TARGET),
            margin(rows),
            -v,
        )

    return max(GAINS, key=rank)


def replace(x, y, sign, gain):
    """Change only the input factor. Bound each step before storage rounding."""
    import torch

    if x.shape != y.shape or len(x) != 4 or sign not in (-1, 1) or gain not in GAINS:
        raise ValueError("Wrong input factors")
    d = y.float() - x.float()
    scale = x.float().norm()
    length = d.norm()
    if not 0 < length < math.inf or not 0 < scale < math.inf:
        raise ValueError("Degenerate repair")
    out = (x.float() + sign * min(float(gain), float(CAP * scale / length)) * d).to(x)
    step = float((out.float() - x.float()).norm() / scale)
    if not torch.isfinite(out).all() or not 0 < step <= CAP + 0.001:
        raise ValueError("Invalid rounded update")
    return out, step


def factors(original, matched, selection, arm, gain):
    import torch

    which = signs(selection, arm)
    entries = []
    steps = {}
    for i, (a, w), (target, v) in zip(p.SITES, original, matched, strict=True):
        if not torch.equal(v, w):
            raise ValueError("Output parameters changed")
        if i in which:
            a, steps[str(i)] = replace(a, target, which[i], gain)
        entries.append((a, w))
    return entries, steps


def probe(engine, batch, saved, site, shift, mode):
    """Capture the original projection before the adapter hook adds its contribution."""
    if mode not in MODES:
        raise ValueError("Wrong intervention")
    body = q.core.backbone_of(engine)
    down = body.layers[site].mlp.down_proj
    u, v, gold = batch[1]
    pos = u, v
    raw = []

    def before(module, args, out):
        raw.append(out[pos].clone())

    def after(module, args, out):
        result = out.clone()
        if mode == "mute":
            result[pos] = raw[0]
        else:
            offset = shift if mode == "add" else -shift
            result[pos] = (out[pos].float() + offset).to(out)
        return result

    with (
        down.register_forward_hook(before, prepend=True),
        down.register_forward_hook(after),
    ):
        hidden = c.h.replay.suffix(body, saved, pos, site)
    if len(raw) != 1:
        raise ValueError("Incorrect hook coverage")
    return c.metric(engine.model.lm_head(hidden).float(), gold)


def screen(engine, items, params):
    import torch

    body = q.core.backbone_of(engine)
    xs = p.gather(engine, items)
    shifts = {
        i: 2 * (p.targets(xs[i], a)[:, 0] @ w.float().T)
        for i, (a, w) in zip(p.SITES, params, strict=True)
    }
    base = []
    sites = {str(i): {key: [] for key in MODES} for i in p.SITES}
    for j, batch in enumerate(c.opening_batches(engine, items)):
        ids, (u, v, gold) = batch
        pos = u, v
        saved, hid = c.h.replay.trace(body, (ids, pos))
        if not torch.equal(hid, c.h.replay.suffix(body, saved, pos, 0)):
            raise ValueError("Prefix replay changed the original")
        baseline = engine.model.lm_head(hid).float()
        base += c.metric(baseline, gold)
        for i in p.SITES:
            shift = shifts[i][j * m.BATCH : (j + 1) * m.BATCH]
            for key in MODES:
                sites[str(i)][key] += probe(engine, batch, saved, i, shift, key)
        if not torch.equal(q.forward(engine, batch), baseline):
            raise ValueError("Layer intervention persisted")
        del saved
    return {"base": base, "sites": sites}


def validate(data, ref, parent):
    scans = data["scans"]
    if set(scans) != set(PROBES) or data["before"] != ref["before"]:
        raise ValueError("Changed diagnostic panel")
    for k, s in scans.items():
        c.check_rows(s["base"])
        if k != "Select" and s["base"] != ref["before"][k]:
            raise ValueError("Changed site reference")
        if set(s["sites"]) != set(map(str, p.SITES)):
            raise ValueError("Incomplete layer coverage")
        for obs in s["sites"].values():
            if set(obs) != set(MODES):
                raise ValueError("Incomplete interventions")
            for mode, rows in obs.items():
                c.check_rows(rows)
                if mode != "mute" and any(
                    x != s["base"][j] for j, x in enumerate(rows) if j not in TARGET
                ):
                    raise ValueError("Unrelated prompt changed")
    chosen = choose(scans["Select"]["sites"])
    gain = select_gain(scans["Rank"]["base"], data["screen"])
    if (
        chosen != data["chosen"]
        or gain != data["gain"]
        or set(data["files"]) != set(ARMS)
    ):
        raise ValueError("Modified intervention or strength")
    sums = {parent["sha256"]}
    for name, v in data["files"].items():
        if (
            v["signs"] != {str(i): d for i, d in signs(chosen, name).items()}
            or v["steps"].keys() != v["signs"].keys()
            or not all(0 < x <= CAP + 0.001 for x in v["steps"].values())
        ):
            raise ValueError("Different layer edit")
        if any(
            v[k] != parent[k]
            for k in ("parameters", "bytes", "adapter", "model", "widths")
        ) or (
            v["adapter"] != path(name).stat().st_size
            or v["bytes"] != model(name).stat().st_size + v["adapter"]
        ):
            raise ValueError("Mismatched deployment")
        if set(v["weight"]) != {"Rank", *e.PANELS}:
            raise ValueError("Missing opening check")
        for rows in v["weight"].values():
            c.check_rows(rows)
        sums.add(v["sha256"])
    if (
        len(sums) != 4
        or data["files"][ARMS[0]]["weight"]["Rank"] != data["screen"][str(gain)]
    ):
        raise ValueError("Duplicate or changed export")
    for i, _ in chosen:
        steps = [v["steps"][str(i)] for v in data["files"].values()]
        if max(steps) > min(steps) * 1.01:
            raise ValueError("Unequal control displacements")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed site experiment")
    parent = read(old.DONE)
    if digest(parent["data"]) != parent["digest"]:
        raise ValueError("Changed parent")
    validate(doc["data"], p.records(), parent["data"]["files"][PARENT])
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
    layout = parent["layouts"][PARENT]
    book = c.h.copies(engine, gg, source, all_masks=True)
    params = [book[i][layout[i]][1] for i in p.SITES]
    matched = port.load_factors(gg, p.path(p.ARMS[0]), 8, "cuda")
    base = parent["files"][PARENT]
    original = port.load_factors(gg, old.path(PARENT), 8, "cuda")
    if not all(
        torch.equal(a, x) and torch.equal(w, y)
        for (a, w), (x, y) in zip(params, original, strict=True)
    ):
        raise ValueError("Assembled factors differ from previous deployment")

    def measure(fit, panels):
        edited = [{n: book[i][n]} for i, n in enumerate(layout)]
        for i, pair in zip(p.SITES, fit, strict=True):
            edited[i][layout[i]] = (book[i][layout[i]][0], pair)
        with b.change(engine, edited, layout):
            return c.measure(engine, panels)

    with b.change(engine, book, layout):
        scans = {"Select": screen(engine, groups["Select"], params)}
        chosen = choose(scans["Select"]["sites"])
        print("Frozen site signs", chosen, flush=True)
        scans["Rank"] = screen(engine, groups["Rank"], params)
    if scans["Rank"]["base"] != ref["before"]["Rank"]:
        raise ValueError("Changed ranking sample")
    tested = {}
    for gain in GAINS:
        fit, _ = factors(params, matched, chosen, ARMS[0], gain)
        tested[str(gain)] = measure(fit, {"Rank": groups["Rank"]})["Rank"]
    gain = select_gain(scans["Rank"]["base"], tested)
    print("Frozen gain", gain, flush=True)
    panels = {k: groups[k] for k in ("Rank", *e.PANELS)}
    with b.change(engine, book, layout):
        scans["Check"] = screen(engine, groups["Check"], params)
        before = c.measure(engine, panels)
    if before != ref["before"]:
        raise ValueError("Changed original predictions")
    data = {
        "before": before,
        "scans": scans,
        "chosen": chosen,
        "gain": gain,
        "screen": tested,
        "files": {},
    }
    packed = q.m.base.decode(gg, model(ARMS[0]), base["model"])
    for name in ARMS:
        fit, steps = factors(params, matched, chosen, name, gain)
        result = measure(fit, panels)
        saved = q.fit.down_lora.export(gg, path(name), fit, layers=p.SITES, alpha=8)
        if not all(
            torch.equal(a, x) and torch.equal(w, y)
            for (a, w), (x, y) in zip(fit, saved, strict=True)
        ):
            raise ValueError("Reload changed a factor")
        with b.f.apply(engine, packed, saved, sites=p.SITES):
            if c.measure(engine, panels) != result:
                raise ValueError("Reload changed decisions")
        with b.change(engine, book, layout):
            if c.measure(engine, panels) != before:
                raise ValueError("Original actions failed to repeat")
        data["files"][name] = {
            **{
                k: base[k]
                for k in ("model", "widths", "bytes", "adapter", "parameters")
            },
            "sha256": checksum(path(name)),
            "weight": result,
            "steps": steps,
            "signs": {str(i): v for i, v in signs(chosen, name).items()},
        }
        print("Verified signs and rollback", name, flush=True)
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    ref = p.checked()
    parent = old.checked()
    source = old.r.SOURCE.checked()
    gg, src, sha, engine = c.mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(engine, gg, parent, source, ref)
    if (
        cfg != config()
        or checksum(src) != sha
        or fingerprint != q.m.base.fingerprint(engine.model)
    ):
        raise ValueError("Changed source or rollback")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified adapter sites", flush=True)


if __name__ == "__main__":
    run()
