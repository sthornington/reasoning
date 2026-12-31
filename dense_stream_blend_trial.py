"""Verified loading, complete searches, native trajectory comparisons and rollback."""

import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_stream_blend_pack as pack
from binding_portable import checksum
from width_study import read

b, p, c = pack.b, pack.p, pack.c
path = b.path
s = path.s
CONTROL = p.plan.RANDOM
RESTORE = "restore"
ORDER = (b.DRIFT, b.PAIR, b.PERM, b.STATE, *b.ENDPOINTS, RESTORE)
TOOLS = s.TOOLS
LOAD = b.ROOT / "smoke.json"
SCRIPT = Path(__file__)
START = "**Can a shared projection keep useful parts of both residual groups?**"


def load_config():
    return {
        "driver": checksum(SCRIPT),
        "smoke": s.load.config(),
        "inputs": [read(pack.marker(a))["digest"] for a in b.ORDER],
    }


def loaded(file=LOAD):
    results = c.load(file, load_config())
    if results != {a: [p.WIDTH, 131072] for a in b.ORDER}:
        raise ValueError("Incomplete blend check")
    return results


def smoke():
    if LOAD.is_file():
        return loaded()
    s.load.checked()
    cfg = load_config()
    data = {}
    for a in b.ORDER:
        pack.checked(a, verify=True)
        result = subprocess.run(
            [
                s.load.EXE,
                *pack.paths(a),
                str(p.WIDTH),
                str(p.SMALL - 16 * 4 * (8448 + p.WIDTH)),
            ],
            check=False,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode:
            raise ValueError("Failed CPU verification " + result.stderr[-400:])
        data[a] = list(map(int, result.stdout.split()))
        print("CPU verification", a, data[a], flush=True)
    c.save(LOAD, cfg, data, loaded)


def marker(a, task):
    if a not in ORDER or task != TOOLS:
        raise ValueError("Unknown blend trial")
    return b.ROOT / (task + "-" + a + ".json")


def paths(a):
    return p.paths(CONTROL) if a == RESTORE else pack.paths(a)


def verify(a):
    return p.verify(CONTROL) if a == RESTORE else pack.checked(a, verify=True)


def config(a, task, inputs=None):
    marker(a, task)
    loaded()
    cfg = s.config(CONTROL, task, inputs)
    if a != RESTORE:
        record = pack.checked(a)
        cfg.update(model=record["model"], adapter=record["adapter"])
    cfg.update(
        blend=checksum(SCRIPT), basis_smoke=read(LOAD)["digest"], role="basis-" + a
    )
    return cfg


@cache
def stage():
    runner = s.isolated(s.previous)
    runner.p = SimpleNamespace(BASE=None, RESET=None, paths=paths, verify=verify)
    runner.marker, runner.config = marker, config
    native = runner.checked

    def checked(a, task, file=None, inputs=None):
        results = native(a, task, file, inputs)
        if a == RESTORE:
            s.stage().checked(CONTROL, task)
            if s.t.replay(read(file or marker(a, task)), "direct") != s.t.replay(
                read(s.marker(CONTROL, task)), "direct"
            ):
                raise ValueError("Failed original tool replay")
        return results

    runner.checked = checked
    return runner


def tap(a):
    marker(a, TOOLS)
    return b.ROOT / ("tap-" + a + ".json")


@cache
def recorder():
    m = s.isolated(path)
    m.marker = lambda k, a: tap(a)
    m.trials = SimpleNamespace(
        stage=lambda k: stage(),
        verify=lambda k, a: verify(a),
        paths=lambda k, a: paths(a),
        config=lambda k, a, task: config(a, task),
        marker=lambda k, a, task: marker(a, task),
        RESTORE=None,
    )
    original = m.checked

    def checked(k, a, file=None, *, verify=True):
        info = original(k, a, file, verify=verify)
        if a == RESTORE and info != path.checked(CONTROL, b.audit.BASE, verify=verify):
            raise ValueError("Residual rollback failed")
        return info

    m.checked = checked
    return m


def joblist():
    from campaign import Work

    local = ("flock", ".local/action-fit.lock")
    gpu = c.d.job().command[:-2]
    yield Work(
        "basis-fit",
        b.DONE,
        (*local, "./run-block-cut", "--stream-blend"),
        tuple(path.marker(k, b.audit.BASE) for k in b.audit.fold.LAYOUTS),
    )
    for a in b.ORDER:
        yield Work(
            "basis-pack-" + a,
            pack.marker(a),
            (*local, "./run-block-cut", "--stream-blend-pack", a),
            (b.DONE,),
        )
    yield Work(
        "basis-smoke",
        LOAD,
        (*local, ".local/research-tools/bin/python", "-u", SCRIPT.name, "smoke"),
        (s.load.DONE, *(pack.marker(a) for a in b.ORDER)),
    )
    prev = LOAD
    for a in ORDER:
        yield Work(
            "basis-tools-" + a,
            marker(a, TOOLS),
            (*gpu, SCRIPT.name, "tools", a),
            (prev, s.marker(CONTROL, TOOLS)),
        )
        yield Work(
            "basis-path-" + a,
            tap(a),
            (*gpu, SCRIPT.name, "tap", a),
            (marker(a, TOOLS), path.READY),
        )
        prev = tap(a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "smoke":
            smoke()
        elif sys.argv[1] == "tools":
            arm = sys.argv[2]
            stage().run(arm, TOOLS)
            verify(arm)
        elif sys.argv[1] == "tap":
            recorder().run(CONTROL, sys.argv[2])
        else:
            raise ValueError("Unknown stage")
