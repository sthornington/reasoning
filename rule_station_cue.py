"""Cross guidance with a fixed work setting on the same local MCP records."""

import asyncio
import sys

import rule_station as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = s.d.ROOT / "instruction"
ADDED = "guided"
REMOVED = "unguided"
MODES = {ADDED: "direct", REMOVED: "deliberating"}
ROLES = {ADDED: s.ARMS, REMOVED: ("during", "shield")}


def marker(arm, key):
    if arm not in ROLES.get(key, ()):
        raise ValueError("Unregistered guidance control")
    return ROOT / f"{arm}-{key}.json"


def job(arm, key):
    from campaign import Work

    needs = tuple(s.marker(arm, m) for m in s.MODES)
    return Work(
        f"station-{arm}-{key}",
        marker(arm, key),
        (*s.job(arm, "direct").command[:-3], "rule_station_cue.py", arm, key),
        needs,
    )


def config(arm, key):
    marker(arm, key)
    mode = MODES[key]
    base = s.config(arm, mode)
    return {
        **base,
        "cue": key,
        "guidance": digest(s.e.guidance() if key == ADDED else ""),
        "references": [read(s.marker(arm, k))["digest"] for k in s.MODES],
    }


def engine(client, mode, batch, key):
    if mode != MODES[key]:
        raise ValueError("Mismatched budget")
    student = s.e.Student(client, mode, batch)
    text = s.e.guidance()
    if not text.strip() or student.advice != ("" if key == ADDED else text):
        raise ValueError("Unexpected instructions")
    student.advice = text if key == ADDED else ""
    return student


def checked(arm, key, file=None):
    doc = read(file or marker(arm, key))
    data = doc["data"]
    if config(arm, key) != doc["config"] or doc["digest"] != digest(data):
        raise ValueError("Changed policy")
    s.validate_buffers(data["buffers"])
    return s.score(data, MODES[key], s.d.load()), data


def run(arm, key):
    ROOT.mkdir(parents=True, exist_ok=True)
    file = marker(arm, key)
    for mode in s.MODES:
        s.checked(arm, mode)
    cfg = config(arm, key)
    model, adapter = s.paths(arm)

    def verify():
        if checksum(model) != cfg["model"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Changed model")

    verify()
    log = file.with_suffix(".log")
    with (
        log.open("w") as stream,
        s.e.server(
            model,
            str(s.t.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=s.e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        s.e.pr.check_template(client)
        s.t.live.criterion.verify_adapter(client, adapter)
        runner = engine(client, cfg["mode"], cfg["batch"], key)
        data = asyncio.run(s.collect(runner, cfg["mode"]))
        s.t.live.criterion.verify_adapter(client, adapter)
    data["buffers"] = s.t.live.criterion.t.budgets(
        log.read_text(errors="replace"), arm, adapter=True
    )
    verify()
    tmp = file.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    groups, _ = checked(arm, key, tmp)
    tmp.replace(file)
    print(
        "Verified",
        arm,
        key,
        {k: len(hits) for k, (_, hits) in groups.items()},
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
