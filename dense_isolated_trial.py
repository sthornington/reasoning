"""Test the four directions alone against the same physical cuts without any adapter."""

import sys
from pathlib import Path

import dense_isolated_rows as edit
from binding_portable import checksum
from width_study import read

f, v, c = edit.f, edit.f.v, edit.c
p, t, h = v.p, v.t, v.h
ROOT = edit.ROOT / "checks"
BARE, ONLY, REOPEN = ORDER = ("bare", "only", "reopen")


def key(k, m):
    if k not in f.LAYOUTS or m not in ORDER:
        raise ValueError("Unregistered file")
    return k + "/" + m


def marker(k, m, mode):
    if mode not in (v.TOOLS, v.THINK):
        raise ValueError("Unknown skill")
    return ROOT / (key(k, m).replace("/", "-") + "-" + mode + ".json")


def config(name, mode, inputs=None):
    k, m = name.split("/")
    marker(k, m, mode)
    cfg = v.config(k, mode, inputs)
    if m == ONLY:
        cfg["adapter"] = edit.records()["files"][k]
    elif mode == v.TOOLS:
        cfg["adapter"] = None
    else:
        cfg.pop("adapter")
    return {
        **cfg,
        "role": "isolated-" + k + "-" + m,
        "driver": checksum(Path(__file__)),
        "correction": read(edit.DONE)["digest"],
    }


def checked(name, mode, file=None, inputs=None):
    k, m = name.split("/")
    doc = read(file or marker(k, m, mode))
    cfg = config(name, mode, inputs)
    if m == REOPEN:
        style = "direct" if mode == v.TOOLS else "reserve"
        checked(key(k, BARE), mode, inputs=inputs)
        if t.replay(doc, style) != t.replay(read(marker(k, BARE, mode)), style):
            raise ValueError("Original deployment did not replay")
    if mode == v.TOOLS:
        return t.groups(doc, cfg)
    first = read(marker(k, m, v.TOOLS))
    t.groups(first, config(name, v.TOOLS))
    if any(
        cfg.get(j) != first["config"].get(j)
        for j in ("model", "adapter", "driver", "correction")
    ):
        raise ValueError("Deployment changed between tests")
    panel = (inputs or h.dataset())[0]
    qs, games, _ = panel
    h.live.verify_panel_inputs(cfg, panel)
    _, pairs, groups = h.live.check_panel(doc, cfg, qs, games)
    if set(groups) != set(h.repeat.DOMAINS) or any(
        len(g) != 16 for g in groups.values()
    ):
        raise ValueError("Incomplete questions")
    scores = {task: {i for i in ids if pairs[i]} for task, ids in groups.items()}
    scores["unaided"] = set.union(*(scores[j] for j in h.UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k, m, mode):
    dest = marker(k, m, mode)
    name = key(k, m)
    if dest.exists():
        return checked(name, mode)
    ROOT.mkdir(exist_ok=True, parents=True)
    inputs = h.dataset() if mode == v.THINK else None
    model = p.paths(k)[0]
    adapter = edit.path(k) if m == ONLY else None
    cfg = config(name, mode, inputs)

    def verify():
        if checksum(model) != cfg["model"] or (
            checksum(adapter) if adapter else None
        ) != cfg.get("adapter"):
            raise ValueError("Different files")

    verify()
    if mode == v.TOOLS:
        return t.evaluate(name, mode, model, dest, adapter, config, checked)
    tmp = dest.with_suffix(".pending.json")
    h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=t.search.c.m.runtime.SERVER,
        adapter=adapter,
        panel_inputs=inputs[0],
    )
    verify()
    out = checked(name, mode, tmp, inputs)
    tmp.replace(dest)
    print("Verified", name, {task: len(ids) for task, ids in out.items()}, flush=True)


def jobs(mode):
    from campaign import Work

    for j, m in enumerate(ORDER):
        for k in reversed(f.LAYOUTS):
            prev = (
                marker(k, ORDER[j - 1], mode)
                if j
                else edit.DONE
                if mode == v.TOOLS
                else marker(k, REOPEN, v.TOOLS)
            )
            yield Work(
                "isolated-" + mode + "-" + k + "-" + m,
                marker(k, m, mode),
                (*c.d.job().command[:-2], "dense_isolated_trial.py", k, m, mode),
                (prev, v.marker(p.BASE, mode)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
