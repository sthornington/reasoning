"""Replay native one-step decisions under each adapter and demand exact rollback."""

import subprocess
import sys
from pathlib import Path
from statistics import mean

import rule_joint_replay as replay
import rule_restore_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

trace = fit.trace
j = replay.j
CONDITIONS = ("source", "base", *fit.MODES)


def marker(k):
    return trace.root(k) / "native.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-restore-replay-" + k,
        marker(k),
        (*j.job().command[:-1], "rule_restore_replay.py", k),
        (fit.marker(k),),
    )


def sources():
    return (*replay.sources()[:2], Path("rule_restore_replay.cpp").read_text())


def config(k):
    cfg, groups, _ = j.config()
    return {
        "version": 1,
        "code": digest(sources()),
        "calibration": digest(cfg),
        "fit": digest(read(fit.marker(k))),
        "conditions": list(CONDITIONS),
    }, groups


def parse(text):
    lines = iter(text.splitlines())
    data = {}
    for idx, key in enumerate(CONDITIONS):
        label = key if idx < 2 else str(idx - 2)
        data[key] = [j.observation(next(lines, ""), label) for _ in range(44)]
        if idx >= 2 and next(lines, None) != "RESTORED " + label:
            raise ValueError("Missing exact replay")
    if next(lines, None) is not None:
        raise ValueError("Unexpected output")
    return data


def stats(groups, data):
    if (
        set(data) != set(CONDITIONS)
        or any(len(q) != 44 for q in data.values())
        or any(v != 0 for _, v in data["source"])
    ):
        raise ValueError("Changed calibration")
    out = {}
    for key, values in data.items():
        hits = sum(
            a == b for (a, _), (b, _) in zip(data["source"], values, strict=True)
        )
        costs = [
            j.cost(group, values[i * 22 : (i + 1) * 22])
            for i, group in enumerate(groups)
        ]
        out[key] = (hits, mean(costs), *costs)
    return out


def checked(k):
    doc = read(marker(k))
    cfg, groups = config(k)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Altered native replay")
    return stats(groups, doc["data"])


def run(k):
    cfg, groups = config(k)
    root = trace.root(k)
    meta = trace.control(k)
    paths = [trace.trial.study(z).path(z) for z in (trace.DONORS[k], k)]
    keys = [k + "-" + mode for mode in fit.MODES]

    def verify():
        fit.checked(keys[0])
        if cfg != config(k)[0] or any(
            checksum(p) != meta[v]
            for p, v in zip(paths, ("donor", "recipient"), strict=True)
        ):
            raise ValueError("Different deployment")

    verify()
    for filename, content in zip(
        ("network_head.h", "network_body.h", "check.cpp"), sources(), strict=True
    ):
        (root / filename).write_text(content)
    exe = root / "check"
    j.g.t.r.test.t.build(root / "check.cpp", exe)
    with (root / "native.log").open("w") as log:
        proc = subprocess.run(
            [exe, *paths, str(len(meta["after"])), *(fit.path(a) for a in keys)],
            input=j.prefix(groups),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = parse(proc.stdout)
    verify()
    stats(groups, data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified rollback", k, checked(k))


if __name__ == "__main__":
    run(sys.argv[1])
