"""Repeat the matched tests after isolating task detection from evidence selection."""

import sys
from functools import cache
from pathlib import Path

import dense_three_compare_refit as edit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, e = edit.t, edit.e
ROOT = edit.ROOT
BUILD = ROOT / "build.json"
SCRIPT = Path(__file__)


def program(mode):
    text = t.program(mode)
    for old, new in (
        ("mode==2 || mode==-2", "mode==2 || mode==-2 || mode==3"),
        (
            "if(mode==0 || slot<0)",
            "if(mode==0 || slot<0 || (mode==3 && decision[24]<0.7f))",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Changed decoder interface")
        text = text.replace(old, new)
    return text


def config(arm):
    return {
        "script": checksum(SCRIPT),
        "runner": stage().built(),
        "arm": arm,
        "model": e.config()["model"],
        "weight": edit.checked()["files"][edit.BASE if arm == edit.RESET else arm],
        "reference": read(t.marker(e.RESET))["digest"],
        "fit": read(edit.READY)["digest"],
        "inputs": digest(t.inputs()),
    }


def checked(arm, file=None):
    path = stage().marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Damaged generation")
    out = t.b.parse(raw.read_bytes(), t.N)
    if arm == edit.BASE and out[0] != t.checked(e.CROSS)[0]:
        raise ValueError("Prior decisions changed")
    if arm == edit.RESET and out[0] != checked(edit.BASE)[0]:
        raise ValueError("Changed after reset")
    return out


@cache
def stage():
    x = t.f.p.tr.trial.isolate(t)
    x.ROOT, x.BUILD, x.e = ROOT, BUILD, edit
    x.program, x.config, x.checked = program, config, checked
    x.inputs = t.inputs
    spec, built = x.spec, x.built
    x.spec = lambda: {**spec(), "refit": checksum(SCRIPT)}
    x.built = lambda file=BUILD: built(file)
    return x


def jobs():
    from campaign import Work

    yield Work(
        "compare-repeat-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (t.BUILD, edit.g.FORMS),
    )
    deps = [t.marker(e.RESET), BUILD, edit.READY]
    for arm in edit.ORDER:
        path = stage().marker(arm)
        yield Work(
            "compare-repeat-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            stage().run(sys.argv[1])
