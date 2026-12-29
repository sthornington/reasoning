"""Replay registered evidence tasks with the verified rank-one column edit."""

import asyncio
import math
import sys

import criterion_trial as criterion
import rule_card_write as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = w.trace.t
year = w.trace.year
c = t.c
season = year.other.season
ARMS = (*w.POLICIES, "restored")
LATE = (*w.LATE, "late-restored")
PANELS = ("direct", "year")


def marker(k, task):
    if k not in (*ARMS, *LATE) or task not in PANELS:
        raise ValueError("Unexpected deployment")
    return w.ROOT / (k + "-" + task + ".json")


def original(task):
    return t.marker(w.BASE, "direct") if task == "direct" else year.marker(w.BASE)


def job(k, task):
    from campaign import Work

    deps = [w.LATE_DONE if k in LATE else w.DONE, original(task)]
    if k == "late-restored":
        deps.extend(marker(name, task) for name in w.LATE)
    if k == "restored":
        deps.extend(marker(name, task) for name in w.POLICIES)
    return Work(
        "rule-card-live-" + task + "-" + k,
        marker(k, task),
        (*t.job(w.BASE, "direct").command[:-3], "rule_card_live.py", k, task),
        tuple(deps),
    )


def config(k, task):
    marker(k, task)
    files = w.trace.inventory(w.BASE)
    cfg = (
        t.config(w.BASE, "direct", files)
        if task == "direct"
        else year.config(w.BASE, files)
    )
    return {
        **cfg,
        "adapter": None
        if k in ("restored", "late-restored")
        else w.checked(k)[k]["sha256"],
        "reference": digest(read(original(task))),
        "method": k,
        "panel": task,
    }


def results(task, data, cfg):
    common = {key: v for key, v in data.items() if key != "buffers"}
    costs = data["buffers"]
    if set(costs) != {"model", "compute", "KV"} | (
        {"adapter"} if cfg["adapter"] else set()
    ) or not all(math.isfinite(v) and v > 0 for v in costs.values()):
        raise ValueError("Invalid deployment costs")
    bare = {**common, "buffers": {k: v for k, v in costs.items() if k != "adapter"}}
    scores = c.score(bare, cfg) if task == "direct" else year.values(bare)
    if not cfg["adapter"]:
        old = read(original(task))["data"]
        for key in ("first", "second"):
            if old[key]["rows"] != data[key]["rows"]:
                raise ValueError("Base decisions did not replay")
    return scores


def checked(k, task):
    doc = read(marker(k, task))
    cfg = config(k, task)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Altered decisions")
    return results(task, doc["data"], cfg), doc["data"]


def run(k, task):
    cfg = config(k, task)
    file = t.study(w.BASE).path(w.BASE)
    edit = w.path(k) if cfg["adapter"] else None
    log = marker(k, task).with_suffix(".log")
    if checksum(file) != cfg["model"]:
        raise ValueError("Wrong file")
    e = c.g.e
    slots = cfg["batch"]
    data = {}
    with (
        log.open("w") as stream,
        e.server(
            file,
            str(c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        if edit:
            criterion.verify_adapter(client, edit)
        for key, bench in (("first", c.g.t.task), ("second", c.g)):
            student = e.Student(client, "direct", slots)
            calls = (
                bench.evaluate(student, "direct")
                if task == "direct"
                else season.evaluate(student, "direct", label=key)
            )
            rows = asyncio.run(calls)
            data[key] = {
                "rows": rows,
                "seconds": sum(call[-1] for call in student.engine.calls),
            }
    data["buffers"] = criterion.t.budgets(
        log.read_text(errors="replace"), k, adapter=bool(edit)
    )
    if checksum(file) != cfg["model"] or cfg != config(k, task):
        raise ValueError("Changed deployment")
    results(task, data, cfg)
    write(marker(k, task), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, task)
    print("Verified", task, k)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
