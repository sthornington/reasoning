"""Run the actual static exports on complete tool, reading and unaided tasks."""

import math
import sys

import capacity_live as c
import rule_bridge_trial as test
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

b = test.b
RAW = b.slots.SIZES[b.N]
FILES = ("matched", "copy")
PANELS = {"fresh": c.fresh, "repeat": c.repeat}
TASKS = ("direct", *PANELS)


def marker(k, task):
    if k not in FILES or task not in TASKS:
        raise ValueError("Unknown generalization trial")
    return b.ROOT / "general" / f"{task}-{k}.json"


def job(k, task):
    from campaign import Work

    out = marker(k, task)
    origin = next(c.jobs(task, (RAW,)))
    return Work(
        f"rule-bridge-general-{task}-{k}",
        out,
        (*origin.command[:-3], "rule_bridge_general.py", k, task),
        (b.DONE, test.marker(k), c.marker(RAW, task)),
    )


def config(k, task):
    marker(k, task)
    control = c.config(RAW, task)
    files = b.checked()["files"]
    if (
        control["model"] != read(b.DONE)["config"]["sha256"]
        or control["widths"] != [b.WIDTH] * 26
    ):
        raise ValueError("Wrong raw deployment")
    return {**control, "model": files[k]["sha256"], "role": "bridge19-" + k}


def checked(k, task):
    cfg = config(k, task)
    data = read(marker(k, task))
    if task == "direct":
        if cfg != data["config"] or data["digest"] != digest(data["data"]):
            raise ValueError("Wrong evidence run")
        return c.score(data["data"], cfg), data["data"]
    if not all(math.isfinite(v) and v > 0 for v in data["buffers"].values()):
        raise ValueError("Incorrect buffers")
    return c.repeat.summary(data, cfg, tasks=PANELS[task].panel()), data


def run(k, task):
    file = marker(k, task)
    file.parent.mkdir(exist_ok=True, parents=True)
    path = b.path(k)
    cfg = config(k, task)
    c.checked(RAW, task)
    if checksum(path) != cfg["model"]:
        raise ValueError("Different transferred model")
    if task == "direct":
        c.tools(k, task, cfg, output=file, model_path=path)
    else:
        panel = PANELS[task]
        ids = (
            c.fresh.validate(read(c.fresh.INPUTS))
            if task == "fresh"
            else c.repeat.cached()
        )
        c.live.run_plan(
            file,
            cfg,
            model_path=path,
            executable=c.m.runtime.SERVER,
            panel_inputs=(*panel.panel(), ids),
        )
    if config(k, task) != cfg or checksum(path) != cfg["model"]:
        raise ValueError("Changed deployment")
    checked(k, task)
    print(k, task, "verified")


def categories(task, scores):
    if task == "direct":
        return {
            "Search A": (72, scores["first"]["tools"]),
            "Read A": (24, scores["first"]["reading"]),
            "Search B": (120, scores["second"]["minimal"]),
            "Read B": (24, scores["second"]["reading"]),
        }
    return {
        **{name: (8, v) for name, v in scores["groups"].items()},
        "games": (12, scores["wins"]),
    }


def teacher(task):
    if task == "direct":
        return {
            "first": c.g.t.checked("teacher", task, keep_reading=True)[0],
            "second": c.g.checked("teacher", task)[0],
        }
    return PANELS[task].checked("teacher")


def compare(goal, old, new):
    if goal[0] != old[0] or old[0] != new[0] or len(goal[1] | old[1] | new[1]) > old[0]:
        raise ValueError("Inconsistent categories")
    teacher, base, current = goal[1], old[1], new[1]
    return [
        goal[0],
        len(base),
        len(current),
        len(current - base),
        len(base - current),
        len(teacher),
        len(current & teacher),
        len(teacher - current),
        len((current - base) & teacher),
        len((base - current) & teacher),
    ]


def report():
    rows, usage = [], []
    for task in TASKS:
        if not any(marker(k, task).exists() for k in FILES):
            continue
        ref = categories(task, teacher(task))
        baseline = c.checked(RAW, task)
        old = categories(task, baseline[0])
        for k in ("raw", *FILES):
            if k != "raw" and not marker(k, task).exists():
                continue
            values, data = baseline if k == "raw" else checked(k, task)
            cases = categories(task, values)
            if set(cases) != set(old) or set(cases) != set(ref):
                raise ValueError("Incomplete category comparison")
            for name, desired in ref.items():
                rows.append(
                    row(task, k, name, *compare(desired, old[name], cases[name]))
                )
            seconds = (
                sum(data[field]["seconds"] for field in ("first", "second"))
                if task == "direct"
                else values["seconds"]
            )
            usage.append(
                row(task, k, f"{seconds:.2f}", f"{sum(data['buffers'].values()):,.2f}")
            )
    if not rows:
        return []
    return [
        "### Does transferring the gate change games or complete searches?",
        "",
        "These [additional checks](ACTIVATIONS.md#what-happens-off-the-gates-training-task) run the static files with identical tools and evidence. Direct gives 24 tokens per reply. Search requires a complete minimal sequence and verdict. Read supplies the evidence. A and B are separate offline catalogs. Fresh and repeat use 768 tokens on each unaided question or move. Questions must pass in pairs. The interactive games count complete wins. All these panels were used in earlier work.",
        "",
        "Gains and losses compare each file with the original 2.39B deployment. The final two columns restrict changes to cases solved by the 120B teacher. A zero starting score cannot establish preservation.",
        "",
        "| Panel | File | Ability | Cases | Raw | Current | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Time covers inference after loading. Buffers sum the model, cache and compute allocations reported by the server.",
        "",
        "| Panel | File | Seconds | Buffers MiB |",
        "|---|---|---:|---:|",
        *usage,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
