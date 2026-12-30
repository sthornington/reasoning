"""Test each independently reloaded mix of complete feed-forward branches."""

import math
import sys
from pathlib import Path

import dense_tile_compose as x
from binding_portable import checksum
from width_study import read

i = x.i
d = i.d
t = d.t
h = t.h
c = x.c
BASE = x.b.BASE
TRACE, TOOLS, THINK = MODES = ("trace", t.v.TOOLS, t.v.THINK)
RESET = "restore"
ORDER = (*x.ORDER, RESET)
ROOT = x.ROOT / "deploy"


def marker(k, mode):
    if k not in ORDER or mode not in MODES:
        raise ValueError("Unknown mix trial")
    return ROOT / (k + "-" + mode + ".json")


def model(k):
    return x.b.path(BASE) if k == RESET else x.path(k)


def config(k, mode, inputs=None):
    marker(k, mode)
    models = x.verified()["models"]
    if len(set(models.values()) | set(x.b.files()["models"].values())) != 7:
        raise ValueError("Identical assemblies need only one test")
    if mode == TRACE:
        src = d.config(BASE)
        path = d.marker(BASE)
    else:
        src = t.config(BASE, mode, inputs)
        path = t.marker(BASE, mode)
    if src.get("adapter") is not None or src["model"] != x.b.files()["models"][BASE]:
        raise ValueError("Wrong baseline")
    return {
        **src,
        "driver": checksum(Path(__file__)),
        "role": "assembly-" + k,
        "assembly": read(x.DONE)["digest"],
        "source": checksum(path),
        "model": src["model"] if k == RESET else models[k],
    }


def checked(k, mode, file=None, inputs=None):
    path = marker(k, mode)
    cfg = config(k, mode, inputs)
    if mode == TRACE:
        doc = c.load(file or path, cfg)
        raw = path.with_suffix(".bin")
        if (
            raw.stat().st_size != 256 * c.trace.STRIDE
            or checksum(raw) != doc["states"]
            or len(doc["errors"]) != len(d.SITES)
            or any(
                len(z) != 2 or not all(0 <= a < math.inf for a in z)
                for z in doc["errors"]
            )
        ):
            raise ValueError("Changed residual trace")
        if k == RESET and doc != d.checked(BASE):
            raise ValueError("Trace rollback failed")
        return doc
    doc = read(file or path)
    if k == RESET:
        t.checked(BASE, mode, inputs=inputs)
        prior = read(t.marker(BASE, mode))
        what = "direct" if mode == TOOLS else "reserve"
        if t.t.replay(doc, what) != t.t.replay(prior, what):
            raise ValueError("Actions changed on rollback")
    if mode == TOOLS:
        return t.t.groups(doc, cfg)
    prior = read(marker(k, TOOLS))
    t.t.groups(prior, config(k, TOOLS))
    if any(
        prior["config"][tag] != cfg[tag]
        for tag in ("driver", "model", "role", "assembly")
    ):
        raise ValueError("Different model used on tools")
    qs = (inputs or h.dataset())[0]
    h.live.verify_panel_inputs(cfg, qs)
    _, hits, groups = h.live.check_panel(doc, cfg, qs[0], qs[1])
    if set(groups) != set(h.repeat.DOMAINS) or any(
        len(group) != 16 for group in groups.values()
    ):
        raise ValueError("Incomplete panel")
    scores = {key: {a for a in group if hits[a]} for key, group in groups.items()}
    scores["unaided"] = set.union(*(scores[task] for task in h.UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k, mode):
    dest = marker(k, mode)
    if dest.exists():
        return checked(k, mode)
    ROOT.mkdir(exist_ok=True, parents=True)
    path = model(k)
    if mode == TOOLS:
        return t.t.evaluate(k, mode, path, dest, None, config, checked)
    if mode == TRACE:
        d.checked(d.WIDE)
        cfg = config(k, mode)
        raw = dest.with_suffix(".bin")
        c.d.capture_file(path, cfg["model"], c.d.inputs(), raw, held=True)
        ref = d.marker(d.WIDE).with_suffix(".bin")
        errors = [
            t.v.error(d.vectors(ref, site), d.vectors(raw, site)) for site in d.SITES
        ]
        doc = {"states": checksum(raw), "errors": errors}
        c.save(dest, cfg, doc, lambda f: checked(k, mode, f))
        print("Verified assembled file", k, errors, flush=True)
        return
    inputs = h.dataset()
    cfg = config(k, mode, inputs)
    pending = dest.with_suffix(".pending.json")
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong deployment")
    h.live.run_plan(
        pending,
        cfg,
        model_path=path,
        executable=t.t.search.c.m.runtime.SERVER,
        panel_inputs=inputs[0],
    )
    if checksum(path) != cfg["model"]:
        raise ValueError("Model changed")
    scores = checked(k, mode, pending, inputs)
    pending.replace(dest)
    print("Verified", k, mode, {task: len(v) for task, v in scores.items()}, flush=True)


def jobs(mode):
    from campaign import Work

    base = d.marker(BASE) if mode == TRACE else t.marker(BASE, mode)
    prior = base
    for k in ORDER:
        req = [x.DONE, prior]
        if mode == THINK:
            req.append(marker(RESET, TOOLS))
        yield Work(
            "assembly-" + mode + "-" + k,
            marker(k, mode),
            (*c.d.job().command[:-2], "dense_tile_mixed.py", k, mode),
            tuple(req),
        )
        prior = marker(k, mode)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
