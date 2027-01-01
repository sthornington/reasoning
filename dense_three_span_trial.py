"""Autonomous tool trajectories and matched one-step transfer with frozen cost."""

import sys
from functools import cache
from pathlib import Path

import dense_three_span_fit as edit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, t, r = edit.data, edit.t, edit.data.r
ROOT = edit.ROOT
BUILD = ROOT / "native.json"
SCRIPT = Path(__file__)
N = 2 * d.EXAM + 384
SESSIONS = ROOT / "sessions"


def program(mode):
    text = r.program(mode)
    for old, new in (
        ("mode==-2 || mode==3", "mode==-2 || mode==3 || mode==4"),
        ("mode==3 && decision[24]", "mode>=3 && decision[24]"),
        (
            "slot==6 || slot==14 || slot==18",
            "slot==6 || (mode!=4 && (slot==14 || slot==18))",
        ),
        (
            "if(slot==4) pos=pick(1);",
            """if(slot==4) pos=pick(1);
            else if(mode==4 && slot==14) pos=pick(1)+1;
            else if(mode==4 && slot==18) pos=pick(1)+2;""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Changed output vocabulary")
        text = text.replace(old, new)
    return text


@cache
def inputs():
    rows = [x for x, y in d.checked()["data"][d.N :]] + t.inputs()[840:]
    if (
        len(rows) != N
        or len(set(map(tuple, rows))) != N
        or max(map(len, rows)) >= 488
        or N + len(t.b.d.source.repeats(N)) > 1440
        or set(map(tuple, rows)) & set(map(tuple, edit.capture.inputs()))
    ):
        raise ValueError("Wrong evaluation panel")
    return rows


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "runner": stage().built(),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "arm": arm,
        "fit": read(edit.READY)["digest"],
        "weight": edit.checked()["files"][edit.BASE if arm == edit.RESET else arm],
        "inputs": digest(inputs()),
        "reference": read(r.stage().marker(d.refit.BOTH))["digest"],
    }


def checked(arm, file=None):
    path = stage().marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Incorrect command generation")
    out = t.b.parse(raw.read_bytes(), N)
    if arm == edit.BASE and out[0][-384:] != r.checked(d.refit.BOTH)[0][-384:]:
        raise ValueError("Parent short replies changed")
    if arm == edit.RESET and out[0] != checked(edit.BASE)[0]:
        raise ValueError("Failed output restoration")
    return out


@cache
def stage():
    x = t.f.p.tr.trial.isolate(t)
    x.ROOT, x.BUILD, x.e, x.N = ROOT, BUILD, edit, N
    x.program, x.inputs, x.config, x.checked = program, inputs, config, checked
    spec, built = x.spec, x.built
    x.spec = lambda: {**spec(), "decoder": checksum(SCRIPT), "prior": r.stage().built()}
    x.built = lambda file=BUILD: built(file)
    return x


def tool_config(arm):
    return {
        "driver": checksum(SCRIPT),
        "deployment": config(arm),
        "benchmark": d.tools.old.config(t.base.b.MAIN),
        "earlier": read(d.tools.stage().marker(t.e.RESET))["digest"],
    }


@cache
def sessions():
    x = t.f.p.tr.trial.isolate(d.tools)
    x.e, x.trial, x.ROOT, x.config = edit, stage(), SESSIONS, tool_config
    return x.stage()


def jobs():
    from campaign import Work

    yield Work(
        "span-decoder",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (d.READY, r.BUILD),
    )
    deps = [
        BUILD,
        edit.READY,
        r.stage().marker(d.refit.RESET),
        d.tools.stage().marker(t.e.RESET),
    ]
    for key, engine in (("search", sessions()), ("new", stage())):
        for arm in edit.ORDER:
            path = engine.marker(arm)
            yield Work(
                "span-" + key + "-" + arm,
                path,
                (*t.j.c.d.job().command[:-2], SCRIPT.name, key, arm),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        elif sys.argv[1] == "search":
            SESSIONS.mkdir(parents=True, exist_ok=True)
            sessions().run(sys.argv[2])
        elif sys.argv[1] == "new":
            stage().run(sys.argv[2])
        else:
            raise ValueError("Unknown panel")
