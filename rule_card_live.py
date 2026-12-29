"""Replay registered evidence tasks with verified low-rank edits."""

import asyncio
import math
import sys

import criterion_trial as criterion
import rule_card_follow as follow
import rule_card_guard as guard
import rule_card_interaction as interaction
import rule_card_write as w
import rule_restore_replay as restore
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
GRID = (*interaction.ARMS, "grid-restored")
INTACT = (*interaction.INTACT, "intact-restored")
FOLLOW = (*follow.ARMS, "follow-restored")
GUARD = (*guard.ARMS, "guard-restored")
parts = restore.parts
pair = restore.pair
PARTIAL = tuple(k for k in parts.ARMS if parts.base(k) in parts.LIVE)
REPAIRS = (
    *restore.fit.ARMS,
    *restore.fit.RESTORED,
    *PARTIAL,
    *parts.RESTORED,
    *pair.LIVE,
    *pair.RESTORED,
)
PANELS = ("direct", "year")


def base(k):
    if k in REPAIRS:
        return provider(k).base(k)
    return (
        "repeat"
        if k in (*INTACT, *FOLLOW, *GUARD) or k in ("intact", "intact-rerun")
        else w.BASE
    )


def provider(k):
    if k in pair.LIVE or k in pair.RESTORED:
        return pair
    if k in PARTIAL or k in parts.RESTORED:
        return parts
    if k in REPAIRS:
        return restore.fit
    if k in GUARD:
        return guard
    if k in FOLLOW:
        return follow
    return interaction if k in (*GRID, *INTACT) else w


def manifest(k):
    if k in REPAIRS:
        return provider(k).marker(base(k))
    if k in GUARD:
        return guard.DONE
    if k in FOLLOW:
        return follow.DONE
    if k in (*GRID, *INTACT):
        return interaction.manifest(base(k))
    return w.LATE_DONE if k in LATE else w.DONE


def marker(k, task):
    if (
        k not in (*ARMS, *LATE, *GRID, *INTACT, *FOLLOW, *GUARD, *REPAIRS)
        or task not in PANELS
    ):
        raise ValueError("Unexpected deployment")
    return w.ROOT / (k + "-" + task + ".json")


def original(task, k="base"):
    return t.marker(base(k), "direct") if task == "direct" else year.marker(base(k))


def job(k, task):
    from campaign import Work

    deps = [manifest(k), original(task, k)]
    if k in REPAIRS:
        study = provider(k)
        deps.append(restore.marker(base(k), study))
        if study in (parts, pair):
            deps.append(marker(base(k) + "-back", task))
        if k in study.RESTORED:
            modes = ("both",) if study is pair else study.MODES
            deps.extend(marker(base(k) + "-" + m, task) for m in modes)
    if k == "guard-restored":
        deps.extend(marker(name, task) for name in guard.ARMS)
    if k == "follow-restored":
        deps.extend(marker(name, task) for name in follow.ARMS)
    if k == "intact-restored":
        deps.extend(marker(name, task) for name in interaction.INTACT)
    if k == "grid-restored":
        deps.extend(marker(name, task) for name in interaction.ARMS)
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
    files = w.trace.inventory(base(k))
    cfg = (
        t.config(base(k), "direct", files)
        if task == "direct"
        else year.config(base(k), files)
    )
    return {
        **cfg,
        "adapter": None
        if k
        in (
            "restored",
            "late-restored",
            "grid-restored",
            "intact-restored",
            "follow-restored",
            "guard-restored",
            *restore.fit.RESTORED,
            *parts.RESTORED,
            *pair.RESTORED,
        )
        else provider(k).checked(k)[k]["sha256"],
        "reference": digest(read(original(task, k))),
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
        old = read(original(task, cfg.get("method", "base")))["data"]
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
    if k in REPAIRS:
        restore.checked(base(k), provider(k))
    cfg = config(k, task)
    file = t.study(base(k)).path(base(k))
    edit = provider(k).path(k) if cfg["adapter"] else None
    log = marker(k, task).with_suffix(".log")
    if checksum(file) != cfg["model"]:
        raise ValueError("Wrong file")
    data = collect(k, task, file, cfg, edit, log)
    if checksum(file) != cfg["model"] or cfg != config(k, task):
        raise ValueError("Changed deployment")
    results(task, data, cfg)
    write(marker(k, task), {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, task)
    print("Verified", task, k)


def collect(k, task, file, cfg, edit, log, *, mode="direct", student_factory=None):
    if task not in PANELS or (checksum(edit) if edit else None) != cfg["adapter"]:
        raise ValueError("Invalid adapter or panel")
    if mode != "direct" and (
        task != "direct"
        or mode != "deliberating"
        or cfg.get("mode") != mode
        or cfg.get("budget") != 768
    ):
        raise ValueError("Invalid deliberation setup")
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
            student = (student_factory or e.Student)(client, mode, slots)
            calls = (
                bench.evaluate(student, mode)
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
    return data


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
