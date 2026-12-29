"""Replay native one-step decisions under each adapter and demand exact rollback."""

import subprocess
import sys
from pathlib import Path
from statistics import mean

import rule_joint_replay as replay
import rule_restore_fit as fit
import rule_restore_pair as pair
import rule_restore_parts as parts
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

trace = fit.trace
j = replay.j
CONDITIONS = ("source", "base", *fit.MODES)
STUDIES = {(): fit, ("parts",): parts, ("pair",): pair}


def folder(k, study):
    if study is fit:
        return trace.root(k)
    if study in (parts, pair):
        return study.root(k)
    raise ValueError("Unknown repair study")


def marker(k, study=fit):
    return folder(k, study) / "native.json"


def job(k, study=fit):
    from campaign import Work

    extra = next(keys for keys, module in STUDIES.items() if module is study)
    deps = (marker(k),) if extra else ()
    return Work(
        "rule-restore-replay-" + k + ("-" + extra[0] if extra else ""),
        marker(k, study),
        (*j.job().command[:-1], "rule_restore_replay.py", k, *extra),
        (study.marker(k), *deps),
    )


def sources():
    return (*replay.sources()[:2], Path("rule_restore_replay.cpp").read_text())


def config(k, study=fit):
    cfg, groups, _ = j.config()
    return {
        "version": 1,
        "code": digest(sources()),
        "calibration": digest(cfg),
        "fit": digest(read(study.marker(k))),
        "conditions": ["source", "base", *study.MODES],
    }, groups


def parse(text, conditions=CONDITIONS):
    lines = iter(text.splitlines())
    data = {}
    for idx, key in enumerate(conditions):
        label = key if idx < 2 else str(idx - 2)
        data[key] = [j.observation(next(lines, ""), label) for _ in range(44)]
        if idx >= 2 and next(lines, None) != "RESTORED " + label:
            raise ValueError("Missing exact replay")
    if next(lines, None) is not None:
        raise ValueError("Unexpected output")
    return data


def stats(groups, data, conditions=CONDITIONS):
    if (
        set(data) != set(conditions)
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


def checked(k, study=fit):
    doc = read(marker(k, study))
    cfg, groups = config(k, study)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Altered native replay")
    if study is not fit:
        # Separate process, same models, same prefixes, no adapter yet.
        checked(k)
        original = read(marker(k))["data"]
        if any(original[key] != doc["data"][key] for key in ("source", "base")):
            raise ValueError("Changed reference predictions")
    return stats(groups, doc["data"], cfg["conditions"])


def run(k, study=fit):
    cfg, groups = config(k, study)
    root = folder(k, study)
    meta = trace.control(k)
    paths = [trace.trial.study(z).path(z) for z in (trace.DONORS[k], k)]
    keys = [k + "-" + mode for mode in study.MODES]

    def verify():
        study.checked(keys[0])
        if cfg != config(k, study)[0] or any(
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
            [exe, *paths, str(len(meta["after"])), *(study.path(a) for a in keys)],
            input=j.prefix(groups),
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
        )
    data = parse(proc.stdout, cfg["conditions"])
    verify()
    stats(groups, data, cfg["conditions"])
    if study is not fit:
        original = read(marker(k))["data"]
        if any(original[key] != data[key] for key in ("source", "base")):
            raise ValueError("Changed donor or base")
    write(marker(k, study), {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified rollback", k, checked(k, study))


if __name__ == "__main__":
    run(sys.argv[1], STUDIES[tuple(sys.argv[2:])])
