"""Single-row transplants into Joint with the unchanged output vocabulary and decoder."""

import sys
from functools import cache
from pathlib import Path

import dense_three_presence_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

x, e, t = trial.prev, trial.edit, trial.t
ROOT = e.ROOT / "split"
SESSIONS = ROOT / "sessions"
READY = ROOT / "weights.json"
SCRIPT = Path(__file__)
BASE, MONTH, VALUE, RESET = ORDER = (e.BASE, "month", "value", e.RESET)
ROWS = {MONTH: 2, VALUE: 4}


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown row")
    return e.path(e.BASE) if arm in (BASE, RESET) else ROOT / (arm + ".bin")


def transplant(base, trained, arm):
    k = e.offset(ROWS[arm])
    end = k + 4 * e.W
    if len(base) != len(trained) or end > len(base) or base[k:end] == trained[k:end]:
        raise ValueError("Expected a changed projection of fixed size")
    return base[:k] + trained[k:end] + base[end:]


def spec():
    return {"driver": checksum(SCRIPT), "parent": read(e.READY)["digest"], "rows": ROWS}


def files(file=READY):
    e.checked()
    doc = t.j.c.load(file, spec())
    base = path(BASE).read_bytes()
    trained = e.path(e.KEYS).read_bytes()
    if set(doc) != set(ROWS):
        raise ValueError("Missing comparison")
    for arm in ROWS:
        if checksum(path(arm)) != doc[arm] or path(arm).read_bytes() != transplant(
            base, trained, arm
        ):
            raise ValueError("Unexpected transplant")
    return doc


def prepare():
    if READY.exists():
        return files()
    e.checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    for arm in ROWS:
        path(arm).write_bytes(
            transplant(path(BASE).read_bytes(), e.path(e.KEYS).read_bytes(), arm)
        )
    t.j.c.save(READY, spec(), {k: checksum(path(k)) for k in ROWS}, files)


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "arm": arm,
        "weights": files(),
        "file": checksum(path(arm)),
        "original": read(x.stage().marker(x.edit.RESET))["digest"],
        "decoder": x.stage().built(),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "inputs": digest(x.inputs()),
    }


def checked(arm, file=None):
    p = stage().marker(arm)
    doc = t.j.c.load(file or p, config(arm))
    raw = p.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed output")
    out = t.b.parse(raw.read_bytes(), x.N)
    if arm == BASE and out[0] != x.checked(x.edit.BOTH)[0]:
        raise ValueError("Joint baseline changed")
    if arm == RESET and out[0] != checked(BASE)[0]:
        raise ValueError("Different replies after restore")
    return out


def tool_config(arm):
    return {
        "driver": checksum(SCRIPT),
        "deployment": config(arm),
        "original": read(x.sessions().marker(x.edit.RESET))["digest"],
        "benchmark": x.d.tools.old.config(t.base.b.MAIN),
    }


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t)
    z.ROOT, z.N, z.e = ROOT, x.N, sys.modules[__name__]
    z.binary, z.inputs, z.config, z.checked = (
        x.stage().binary,
        x.inputs,
        config,
        checked,
    )
    return z


@cache
def sessions():
    z = t.f.p.tr.trial.isolate(x.d.tools)
    z.e, z.trial, z.config, z.ROOT = (
        sys.modules[__name__],
        x.stage(),
        tool_config,
        SESSIONS,
    )
    s = z.stage()
    verify = s.checked

    def check(arm, file=None):
        result = verify(arm, file)
        if arm == BASE:
            parent = x.sessions().checked(x.edit.BOTH)
            if result[:2] != parent[:2] or result[4] != parent[4]:
                raise ValueError("Different Joint trajectories")
        return result

    s.checked = check
    return s


def jobs():
    from campaign import Work

    yield Work(
        "three-presence-split",
        READY,
        ("python3", "-B", SCRIPT.name, "prepare"),
        (e.READY,),
    )
    deps = [READY, x.stage().marker(x.edit.RESET), x.sessions().marker(x.edit.RESET)]
    for label, engine in (("tools", sessions()), ("direct", stage())):
        for arm in ORDER:
            p = engine.marker(arm)
            yield Work(
                "three-transplant-" + label + "-" + arm,
                p,
                (*t.j.c.d.job().command[:-2], SCRIPT.name, label, arm),
                tuple(deps),
            )
            deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "prepare":
            prepare()
        elif sys.argv[1] == "tools":
            SESSIONS.mkdir(exist_ok=True, parents=True)
            sessions().run(sys.argv[2])
        elif sys.argv[1] == "direct":
            stage().run(sys.argv[2])
        else:
            raise ValueError("Unknown test")
