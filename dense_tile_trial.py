"""Exercise each independently reloaded GGUF without adapters on both panels."""

import sys
from pathlib import Path

import dense_isolated_trial as i
import dense_tile_check as check
from binding_portable import checksum
from width_study import read

v, h, t = i.v, i.h, i.t
b, m = check.b, check.m
BASE, RESET = b.BASE, "reopen"
ORDER = (*m.ARMS, RESET)
ROOT = b.ROOT / "deploy"


def marker(arm, mode):
    if mode not in (v.THINK, v.TOOLS):
        raise ValueError("Wrong panel")
    if arm == BASE:
        return i.marker(BASE, i.BARE, mode)
    if arm not in ORDER:
        raise ValueError("Unknown selection")
    return ROOT / (mode + "-" + arm + ".json")


def config(arm, mode, inputs=None):
    marker(arm, mode)
    cfg = i.config(i.key(BASE, i.BARE), mode, inputs)
    if arm == BASE:
        return cfg
    versions = b.files()["models"]
    if (
        cfg["model"] != versions[BASE]
        or cfg.get("adapter") is not None
        or ("adapter" in cfg) != (mode == v.TOOLS)
    ):
        raise ValueError("Wrong unadapted Local reference")
    return {
        **cfg,
        "driver": checksum(Path(__file__)),
        "role": "tiles-" + arm,
        "fit": read(b.DONE)["digest"],
        "model": versions[BASE if arm == RESET else arm],
        "source": checksum(marker(BASE, mode)),
    }


def checked(arm, mode, file=None, inputs=None):
    if arm == BASE:
        return i.checked(i.key(BASE, i.BARE), mode, file, inputs)
    doc = read(file or marker(arm, mode))
    cfg = config(arm, mode, inputs)
    if arm == RESET:
        checked(BASE, mode, inputs=inputs)
        style = "direct" if mode == v.TOOLS else "reserve"
        if t.replay(doc, style) != t.replay(read(marker(BASE, mode)), style):
            raise ValueError("Reopening Local changed generated actions")
    if mode == v.TOOLS:
        return t.groups(doc, cfg)
    tool = read(marker(arm, v.TOOLS))
    t.groups(tool, config(arm, v.TOOLS))
    if any(
        cfg.get(k) != tool["config"].get(k)
        for k in ("model", "adapter", "driver", "fit")
    ):
        raise ValueError("Different files across capabilities")
    panel = (inputs or h.dataset())[0]
    h.live.verify_panel_inputs(cfg, panel)
    _, hits, groups = h.live.check_panel(doc, cfg, panel[0], panel[1])
    if set(groups) != set(h.repeat.DOMAINS) or any(
        len(g) != 16 for g in groups.values()
    ):
        raise ValueError("Incomplete evaluation")
    scores = {k: {x for x in ids if hits[x]} for k, ids in groups.items()}
    scores["unaided"] = set.union(*(scores[k] for k in h.UNAIDED))
    scores["games"] = {j["uid"] for j in doc["games"] if j["correct"]}
    return scores


def run(arm, mode):
    dest = marker(arm, mode)
    if dest.exists():
        return checked(arm, mode)
    if arm not in ORDER:
        raise ValueError("Missing baseline")
    ROOT.mkdir(exist_ok=True, parents=True)
    model = b.path(BASE if arm == RESET else arm)
    if mode == v.TOOLS:
        return t.evaluate(arm, mode, model, dest, None, config, checked)
    panel = h.dataset()
    cfg = config(arm, mode, panel)
    if checksum(model) != cfg["model"]:
        raise ValueError("Mismatched deployment")
    temp = dest.with_suffix(".pending.json")
    h.live.run_plan(
        temp,
        cfg,
        model_path=model,
        executable=t.search.c.m.runtime.SERVER,
        panel_inputs=panel[0],
    )
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed deployment")
    results = checked(arm, mode, temp, panel)
    temp.replace(dest)
    print("Verified", arm, {k: len(x) for k, x in results.items()}, flush=True)


def jobs(mode):
    from campaign import Work

    for idx, arm in enumerate(ORDER):
        deps = [b.DONE, marker(BASE, mode)]
        if idx:
            deps.append(marker(ORDER[idx - 1], mode))
        if mode == v.THINK:
            deps.append(marker(RESET, v.TOOLS))
        yield Work(
            f"tiles-{mode}-{arm}",
            marker(arm, mode),
            (*i.c.d.job().command[:-2], "dense_tile_trial.py", arm, mode),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
