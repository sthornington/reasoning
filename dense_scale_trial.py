"""Evaluate static base files in both modes, then reopen the untouched cut."""

import sys
from pathlib import Path

import dense_decision_fit as decision
import dense_isolated_trial as i
import dense_scale_export as e
from binding_portable import checksum
from width_study import read

v, h, t, p = i.v, i.h, i.t, i.p
RESET = "reopen"
ORDER = (e.OWN, e.MOVED, e.ROTATED, RESET)
REPEAT = "repeat-even"
FOLLOWUP = (*decision.pos.EDITS, REPEAT)
ROOT = e.ROOT / "deploy"


def key(k, arm):
    if k not in e.fit.CUTS or arm not in ORDER + FOLLOWUP:
        raise ValueError("Invalid transfer")
    return k + "/" + arm


def marker(k, arm, mode):
    if mode not in (v.TOOLS, v.THINK):
        raise ValueError("Unsupported panel")
    return ROOT / (key(k, arm).replace("/", "-") + "-" + mode + ".json")


def config(name, mode, inputs=None):
    k, arm = name.split("/")
    marker(k, arm, mode)
    cfg = i.config(i.key(k, i.BARE), mode, inputs)
    if cfg.get("adapter") is not None:
        raise ValueError("Unexpected adapter")
    source = e.marker(k)
    if arm in FOLLOWUP:
        source = decision.marker(k)
        if arm != REPEAT:
            cfg["model"] = decision.records(k)["files"][arm]["sha256"]
        else:
            cfg["model"] = e.records(k)["files"][e.OWN]["sha256"]
    elif arm != RESET:
        cfg["model"] = e.records(k)["files"][arm]["sha256"]
    return {
        **cfg,
        "role": "common-scale-" + k + "-" + arm,
        "driver": checksum(Path(__file__)),
        "fit": read(source)["digest"],
    }


def checked(name, mode, file=None, inputs=None):
    k, arm = name.split("/")
    doc = read(file or marker(k, arm, mode))
    cfg = config(name, mode, inputs)
    if arm == RESET:
        original = i.marker(k, i.BARE, mode)
        i.checked(i.key(k, i.BARE), mode, inputs=inputs)
        style = "direct" if mode == v.TOOLS else "reserve"
        if t.replay(doc, style) != t.replay(read(original), style):
            raise ValueError("Bare file failed exact replay")
    if arm == REPEAT:
        checked(key(k, e.OWN), mode, inputs=inputs)
        style = "direct" if mode == v.TOOLS else "reserve"
        if t.replay(doc, style) != t.replay(read(marker(k, e.OWN, mode)), style):
            raise ValueError("Even failed exact replay")
    if mode == v.TOOLS:
        return t.groups(doc, cfg)
    prev = read(marker(k, arm, v.TOOLS))
    t.groups(prev, config(name, v.TOOLS))
    if any(
        cfg.get(j) != prev["config"].get(j)
        for j in ("model", "adapter", "fit", "driver")
    ):
        raise ValueError("Files changed between panels")
    panel = (inputs or h.dataset())[0]
    h.live.verify_panel_inputs(cfg, panel)
    qs, games, _ = panel
    _, hits, groups = h.live.check_panel(doc, cfg, qs, games)
    if set(groups) != set(h.repeat.DOMAINS) or any(
        len(a) != 16 for a in groups.values()
    ):
        raise ValueError("Incomplete skills")
    scores = {k: {j for j in ids if hits[j]} for k, ids in groups.items()}
    scores["unaided"] = set.union(*(scores[k] for k in h.UNAIDED))
    scores["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    return scores


def run(k, arm, mode):
    name = key(k, arm)
    dest = marker(k, arm, mode)
    if dest.exists():
        return checked(name, mode)
    ROOT.mkdir(parents=True, exist_ok=True)
    if arm in FOLLOWUP:
        model = e.path(k, e.OWN) if arm == REPEAT else decision.path(k, arm)
    else:
        model = p.paths(k)[0] if arm == RESET else e.path(k, arm)
    if mode == v.TOOLS:
        return t.evaluate(name, mode, model, dest, None, config, checked)
    panel = h.dataset()
    cfg = config(name, mode, panel)
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong file")
    tmp = dest.with_suffix(".pending.json")
    h.live.run_plan(
        tmp,
        cfg,
        model_path=model,
        executable=t.search.c.m.runtime.SERVER,
        panel_inputs=panel[0],
    )
    if checksum(model) != cfg["model"]:
        raise ValueError("File changed")
    scores = checked(name, mode, tmp, panel)
    tmp.replace(dest)
    print("Verified", name, {k: len(v) for k, v in scores.items()}, flush=True)


def jobs(mode):
    from campaign import Work

    for idx, arm in enumerate(ORDER):
        for k in e.fit.CUTS:
            baseline = i.marker(k, i.BARE, mode)
            prev = marker(k, ORDER[idx - 1], mode) if idx else e.marker(k)
            req = (baseline, prev)
            if mode == v.THINK:
                req += (marker(k, RESET, v.TOOLS),)
            yield Work(
                "scale-transfer-" + mode + "-" + k + "-" + arm,
                marker(k, arm, mode),
                (*i.c.d.job().command[:-2], "dense_scale_trial.py", k, arm, mode),
                req,
            )


def followup(k, mode):
    from campaign import Work

    previous = decision.marker(k)
    for arm in FOLLOWUP:
        deps = (marker(k, e.OWN, mode), previous)
        if mode == v.THINK:
            deps += (marker(k, REPEAT, v.TOOLS),)
        dest = marker(k, arm, mode)
        yield Work(
            "decision-" + mode + "-" + k + "-" + arm,
            dest,
            (*i.c.d.job().command[:-2], "dense_scale_trial.py", k, arm, mode),
            deps,
        )
        previous = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
