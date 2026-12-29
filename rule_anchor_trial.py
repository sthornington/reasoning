"""Score independently loaded intact-student edits against the same frozen teacher."""

import math
import sys

import rule_anchor as anchor
import rule_recover_holdout as holdout
import rule_recover_trial as prior
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, live, c, year = prior.t, prior.live, prior.c, prior.year
RESET = "restored"
ARMS = anchor.ARMS
PANELS = (*prior.PANELS, "locked")


def marker(arm, panel):
    if (
        arm not in (*ARMS, RESET)
        or panel not in PANELS
        or (panel == "locked" and arm == RESET)
    ):
        raise ValueError("Unregistered trial")
    return anchor.ROOT / (arm + "-" + panel + ".json")


def reference(panel):
    if panel == "fresh":
        return c.fresh.marker(t.j.wide.MODEL)
    if panel == "locked":
        return holdout.marker(holdout.INTACT)
    return live.original(panel, "intact")


def job(arm, panel):
    from campaign import Work

    deps = [anchor.DONE, reference(panel)]
    if panel in live.PANELS:
        if arm == RESET:
            deps.extend(marker(key, panel) for key in ARMS)
    elif panel == "fresh":
        deps.extend(marker(RESET, task) for task in live.PANELS)
        if arm != RESET:
            deps.append(marker(RESET, panel))
    else:
        deps.extend(
            [marker(arm, "fresh"), holdout.marker(holdout.TEACHER), holdout.INPUTS]
        )
    return Work(
        f"rule-anchor-{arm}-{panel}",
        marker(arm, panel),
        (*t.job("repeat", "direct").command[:-3], "rule_anchor_trial.py", arm, panel),
        tuple(deps),
    )


def jobs():
    yield anchor.job()
    for arm in (*ARMS, RESET):
        for panel in live.PANELS:
            yield job(arm, panel)
    for arm in (RESET, *ARMS):
        yield job(arm, "fresh")


def config(arm, panel):
    marker(arm, panel)
    records = anchor.checked()
    prev = read(reference(panel))
    if panel == "locked":
        holdout.checked(holdout.INTACT)
        cfg = prev["plan"]
    elif panel == "fresh":
        c.fresh.checked(t.j.wide.MODEL)
        cfg = prev["plan"]
    else:
        files = read(t.isolate.DONE)["files"]
        if panel == "direct":
            t.checked("repeat", panel, files)
        else:
            year.checked("repeat", files)
        cfg = prev["config"]
    if cfg["model"] != anchor.config()["model"]:
        raise ValueError("Wrong reference")
    cfg = {
        **cfg,
        "role": "anchor-" + arm,
        "control_record": digest(prev),
        "runtime": c.m.runtime.checked(),
    }
    if arm != RESET:
        cfg["adapter"] = records[arm]["sha256"]
    elif panel in live.PANELS:
        cfg.update(adapter=None, method="intact-restored")
    return cfg


def checked(arm, panel, path=None):
    cfg = config(arm, panel)
    doc = read(path or marker(arm, panel))
    if panel in live.PANELS:
        data = doc["data"]
        if doc["config"] != cfg or digest(data) != doc["digest"]:
            raise ValueError("Changed catalog")
        result = live.results(panel, data, cfg)
        elapsed = sum(data[key]["seconds"] for key in ("first", "second"))
    else:
        data = doc
        tasks = (holdout if panel == "locked" else c.fresh).panel()
        result = c.repeat.summary(data, cfg, tasks=tasks)
        t.b.categories("fresh", result)
        if len(data["games"]) != len(tasks[1]) or len(
            {g["uid"] for g in data["games"]}
        ) != len(tasks[1]):
            raise ValueError("Incomplete games")
        elapsed = result["seconds"]
    buffers = data["buffers"]
    if not all(0 < x < math.inf for x in (elapsed, *buffers.values())):
        raise ValueError("Missing runtime costs")
    return result, (elapsed, buffers)


def run(arm, panel):
    cfg = config(arm, panel)
    dest = marker(arm, panel)
    tmp = dest.with_suffix(".pending.json")
    model = anchor.m.layer_trial.file_info(anchor.MODEL)[0]
    edit = None if arm == RESET else anchor.path(arm)
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed base")
    if panel in live.PANELS:
        data = live.collect(
            cfg["role"], panel, model, cfg, edit, dest.with_suffix(".log")
        )
        write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    else:
        for key in live.PANELS:
            checked(RESET, key)
        inputs = holdout if panel == "locked" else c.fresh
        tokens = inputs.validate(read(inputs.INPUTS))
        c.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            adapter=edit,
            executable=c.m.runtime.SERVER,
            panel_inputs=(*inputs.panel(), tokens),
        )
    if checksum(model) != cfg["model"] or cfg != config(arm, panel):
        raise ValueError("Changed study")
    scores, _ = checked(arm, panel, tmp)
    tmp.replace(dest)
    if panel == "year":
        groups = year.other.categories(scores)
    else:
        groups = t.b.categories("direct" if panel == "direct" else "fresh", scores)
    print("Verified", arm, panel, {k: len(v[1]) for k, v in groups.items()})


if __name__ == "__main__":
    run(*sys.argv[1:])
