"""Intervene only on the up channels for predicted participants at the first answer."""

import subprocess
import sys
import time
from pathlib import Path

import rule_people as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = fit.r
ROOT = fit.ROOT
EXE = ROOT / "select"
CPP = Path("rule_people.cpp")
ARMS = (
    "empty",
    "after",
    "keep",
    "keep-shift",
    "prompt",
    "boost",
    "boost-shift",
    "double",
    "mute",
)


def marker(panel):
    if panel not in fit.probe.FOLDS:
        raise ValueError("Not a recorded panel")
    return ROOT / (panel + ".json")


def job(panel):
    from campaign import Work

    return Work(
        "rule-people-" + panel.lower(),
        marker(panel),
        (*r.job(panel).command[:-2], "rule_people_trial.py", panel),
        (r.marker(panel), fit.DONE),
    )


def sources():
    short, long, driver = r.sources()
    i = driver.index('        sample("gate",')
    j = driver.index("        require(normal==answer(", i)
    return short, long, driver[:i] + CPP.read_text() + driver[j:]


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, data in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", CPP.name), sources(), strict=True
    ):
        (ROOT / name).write_text(data)
    r.test.t.build(ROOT / CPP.name, EXE)


def config(panel):
    marker(panel)
    cfg, items = r.config(panel)
    source = read(r.marker(panel))
    if (
        cfg != source["config"]
        or digest(source["data"]) != source["digest"]
        or checksum(r.states(panel)) != source["data"]["states"]
    ):
        raise ValueError("Changed unmodified run")
    sets = fit.checked()[panel]
    prompts = fit.people(panel)
    request = [*cfg["rows"], *cfg["near"], len(items)]
    for i in range(0, len(items), r.BATCH):
        for seq, _, _ in items[i : i + r.BATCH]:
            request.extend([len(seq), *seq])
        for j in range(i, i + r.BATCH):
            request.extend((sets[j], prompts[j]))
    return (
        {
            "version": 1,
            "model": cfg["model"],
            "baseline": digest(source),
            "masks": digest(sets),
            "payload": digest(request),
            "runner": digest(sources()),
            "arms": list(ARMS),
        },
        items,
        request,
    )


def validate(panel, data):
    r.validate(data, arms=ARMS)
    native = read(r.marker(panel))["data"]
    if (
        data["work"] != native["work"]
        or any(data["results"][k] != native["results"][k] for k in ("empty", "after"))
        or data["states"] != native["states"]
    ):
        raise ValueError("Native states or reference outputs changed")


def checked(panel):
    doc = read(marker(panel))
    if doc["config"] != config(panel)[0] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed intervention")
    validate(panel, doc["data"])
    return doc["data"]


def run(panel):
    with r.trial.mix.source_snapshot():
        cfg, items, request = config(panel)
        file = r.model.path("project")
        if checksum(file) != cfg["model"]:
            raise ValueError("Unexpected deployment")
        build()
        tmp = marker(panel).with_suffix(".partial")
        log = marker(panel).with_suffix(".log")
        with log.open("wb") as fp:
            begin = time.monotonic()
            p = subprocess.run(
                [str(EXE), str(file), str(tmp)],
                input=(" ".join(map(str, request)) + "\n").encode(),
                stdout=subprocess.PIPE,
                stderr=fp,
                check=True,
            )
            elapsed = time.monotonic() - begin
        data = r.parse(p.stdout.decode("ascii"), items, ARMS)
        data.update(
            seconds=elapsed,
            states=checksum(tmp),
            buffers=r.test.d.budgets(
                log.read_text(errors="replace"), r.test.d.t.m.BASE, adapter=False
            ),
        )
        validate(panel, data)
        if checksum(file) != cfg["model"] or cfg != config(panel)[0]:
            raise ValueError("Changed source")
        tmp.unlink()
    write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified",
        panel,
        {
            k: len(fit.probe.trace.PAIRS(v["scores"]))
            for k, v in data["results"].items()
        },
    )


if __name__ == "__main__":
    run(sys.argv[1])
