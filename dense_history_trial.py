"""Test the rank-two updates with the same model and adapter in both panels."""

import sys
from pathlib import Path

import dense_history_fit as fit
import dense_scale_trial as t
from binding_portable import checksum
from width_study import read

e, v, h = t.e, t.v, t.h
ROOT = fit.ROOT / "deploy"
RESET = "reopen"
ORDER = (*fit.ARMS, RESET)


def original(k):
    if k not in fit.f.CUTS:
        raise ValueError("Unknown cut")
    return e.OWN if k == fit.m.C else e.MOVED


def key(k, arm):
    if k not in fit.f.CUTS or arm not in ORDER:
        raise ValueError("Unrecognized history trial")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in (v.TOOLS, v.THINK):
        raise ValueError("Unsupported test")
    return ROOT / (key(k, arm).replace("/", "-") + "-" + mode + ".json")


def config(name, mode, inputs=None):
    k, arm = name.split("/")
    marker(k, arm, mode)
    cfg = t.config(t.key(k, original(k)), mode, inputs)
    if cfg.get("adapter") is not None or ("adapter" in cfg) != (mode == v.TOOLS):
        raise ValueError("Unexpected starting adapter")
    if arm != RESET:
        cfg["adapter"] = fit.records(k)["files"][arm]["sha"]
    return {
        **cfg,
        "driver": checksum(Path(__file__)),
        "fit": read(fit.marker(k))["digest"],
        "source": checksum(t.marker(k, original(k), mode)),
        "role": "history-" + k + "-" + arm,
    }


def checked(name, mode, file=None, inputs=None):
    k, arm = name.split("/")
    cfg = config(name, mode, inputs)
    doc = read(file or marker(k, arm, mode))
    if arm == RESET:
        t.checked(t.key(k, original(k)), mode, inputs=inputs)
        origin = read(t.marker(k, original(k), mode))
        style = "direct" if mode == v.TOOLS else "reserve"
        if t.t.replay(doc, style) != t.t.replay(origin, style):
            raise ValueError("History removal changed actions")
    if mode == v.TOOLS:
        return t.t.groups(doc, cfg)
    tool = read(marker(k, arm, v.TOOLS))
    t.t.groups(tool, config(name, v.TOOLS))
    if any(
        cfg.get(j) != tool["config"].get(j)
        for j in ("model", "adapter", "fit", "driver")
    ):
        raise ValueError("Different deployed files")
    panel = (inputs or h.dataset())[0]
    h.live.verify_panel_inputs(cfg, panel)
    _, wins, groups = h.live.check_panel(doc, cfg, panel[0], panel[1])
    if set(groups) != set(h.repeat.DOMAINS) or any(
        len(g) != 16 for g in groups.values()
    ):
        raise ValueError("Incomplete reasoning tasks")
    scores = {task: {i for i in members if wins[i]} for task, members in groups.items()}
    scores["unaided"] = set.union(*(scores[task] for task in h.UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k, arm, mode):
    name = key(k, arm)
    dest = marker(k, arm, mode)
    if dest.exists():
        return checked(name, mode)
    model = e.path(k, original(k))
    adapter = None if arm == RESET else fit.path(k, arm)
    panel = h.dataset() if mode == v.THINK else None
    cfg = config(name, mode, panel)

    def verify():
        if checksum(model) != cfg["model"] or (
            checksum(adapter) if adapter else None
        ) != cfg.get("adapter"):
            raise ValueError("Wrong deployment")

    verify()
    if mode == v.TOOLS:
        return t.t.evaluate(name, mode, model, dest, adapter, config, checked)
    tmp = dest.with_suffix(".pending.json")
    h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=t.t.search.c.m.runtime.SERVER,
        adapter=adapter,
        panel_inputs=panel[0],
    )
    verify()
    scores = checked(name, mode, tmp, panel)
    tmp.replace(dest)
    print(
        "Verified", name, mode, {key: len(x) for key, x in scores.items()}, flush=True
    )


def jobs(mode):
    from campaign import Work

    for i, arm in enumerate(ORDER):
        for k in fit.f.CUTS:
            deps = [fit.marker(k), t.marker(k, original(k), mode)]
            if i:
                deps.append(marker(k, ORDER[i - 1], mode))
            if mode == v.THINK:
                deps.append(marker(k, RESET, v.TOOLS))
            yield Work(
                f"history-{mode}-{k}-{arm}",
                marker(k, arm, mode),
                (*t.i.c.d.job().command[:-2], "dense_history_trial.py", k, arm, mode),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
