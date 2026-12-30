"""Evaluate each compact adapter and reopen the starting file after the edits."""

import sys
from pathlib import Path

import dense_contrast_fit as b
from binding_portable import checksum
from width_study import read

u, f, c = b.d.u, b.f, b.c
v, p = u.v, u.p
ROOT = b.d.ROOT / "deploy"
ORDER = (*b.ARMS, f.LIVE)


def key(k, arm):
    if k not in f.LAYOUTS or arm not in ORDER:
        raise ValueError("Unregistered deployment")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in u.MODES:
        raise ValueError("Unknown task")
    return ROOT / (key(k, arm).replace("/", "-") + "-" + mode + ".json")


def config(name, mode, inputs=None):
    k, arm = name.split("/")
    marker(k, arm, mode)
    cfg = u.config(u.key(k, f.LIVE), mode, inputs)
    data = b.records(k)
    if arm != f.LIVE:
        cfg["adapter"] = data["files"][arm]["sha256"]
    return {
        **cfg,
        "driver": checksum(Path(__file__)),
        "role": "contrast-" + k + "-" + arm,
        "fit": read(b.marker(k))["digest"],
    }


def checked(name, mode, file=None, inputs=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm, mode))
    cfg = config(name, mode, inputs)
    if arm == f.LIVE:
        old = read(u.marker(k, arm, mode))
        style = "direct" if mode == v.TOOLS else "reserve"
        u.checked(u.key(k, arm), mode, inputs=inputs)
        if v.t.replay(doc, style) != v.t.replay(old, style):
            raise ValueError("Starting actions changed on reopening")
    if mode == v.TOOLS:
        return v.t.groups(doc, cfg)
    prev = read(marker(k, arm, v.TOOLS))
    v.t.groups(prev, config(name, v.TOOLS))
    if any(cfg[j] != prev["config"][j] for j in ("model", "adapter", "fit", "driver")):
        raise ValueError("Different deployment between tasks")
    panel = (inputs or v.h.dataset())[0]
    qs, games, _ = panel
    v.h.live.verify_panel_inputs(cfg, panel)
    _, pairs, groups = v.h.live.check_panel(doc, cfg, qs, games)
    if len(groups) != 7 or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Missing question pairs")
    out = {label: {j for j in ids if pairs[j]} for label, ids in groups.items()}
    out["unaided"] = set.union(*(out[j] for j in v.h.UNAIDED))
    out["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return out


def run(k, arm, mode):
    dest = marker(k, arm, mode)
    name = key(k, arm)
    if dest.exists():
        return checked(name, mode)
    ROOT.mkdir(exist_ok=True, parents=True)
    inputs = v.h.dataset() if mode == v.THINK else None
    cfg = config(name, mode, inputs)
    model = p.paths(k)[0]
    adapter = f.path(k, arm) if arm == f.LIVE else b.adapter(k, arm)

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Deployment changed")

    verify()
    if mode == v.TOOLS:
        return v.t.evaluate(name, mode, model, dest, adapter, config, checked)
    tmp = dest.with_suffix(".pending.json")
    v.h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=v.t.search.c.m.runtime.SERVER,
        adapter=adapter,
        panel_inputs=inputs[0],
    )
    verify()
    scores = checked(name, mode, tmp, inputs)
    tmp.replace(dest)
    print(
        "Verified reasoning",
        name,
        {j: len(ids) for j, ids in scores.items()},
        flush=True,
    )


def jobs(mode):
    from campaign import Work

    for k in f.LAYOUTS:
        if mode == v.TOOLS:
            yield b.job(k)
        prev = b.marker(k) if mode == v.TOOLS else marker(k, f.LIVE, v.TOOLS)
        for arm in ORDER:
            dest = marker(k, arm, mode)
            yield Work(
                "contrast-" + mode + "-" + k + "-" + arm,
                dest,
                (*c.d.job().command[:-2], "dense_contrast_trial.py", k, arm, mode),
                (prev, u.marker(k, f.LIVE, mode), v.marker(p.BASE, mode)),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
