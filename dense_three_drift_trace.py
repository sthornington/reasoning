"""Revisit the same token positions after deploying all 19 repaired projections."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_refold as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

trace = fit.trace
g = trace.g
ROOT = fit.ROOT / "propagation"
SCRIPT = Path(__file__)
EXE, BUILD, READY = ROOT / "sample", ROOT / "native.json", ROOT / "states.json"


def program():
    text = trace.program()
    width = "constexpr int size=4096;"
    if text.count(width) != 1 or fit.M != 2048:
        raise ValueError("Unexpected attention width")
    return text.replace(width, "constexpr int size=2048;")


@cache
def stage():
    z = isolated(trace)
    z.ROOT, z.SCRIPT, z.EXE, z.BUILD, z.READY = ROOT, SCRIPT, EXE, BUILD, READY
    z.SIZE = trace.SIZE // 2
    z.program = program
    z.g = SimpleNamespace(**vars(g))
    z.g.word = SimpleNamespace(PLUS=fit.ALL, deployment=fit.deployment)
    z.g.READY = trace.READY
    z.g.config = lambda: {
        "model": fit.deployment(fit.ALL)[1],
        "fit": read(fit.READY)["digest"],
        "capture": checksum(trace.SCRIPT),
    }
    # The upstream implementation binds paths as default arguments.
    original_built, original_checked = z.built, z.checked
    z.built = lambda file=BUILD: original_built(file)
    z.checked = lambda file=READY: original_checked(file)
    return z


def jobs():
    from campaign import Work

    yield Work(
        "group-drift-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (trace.BUILD,),
    )
    yield Work(
        "group-drift-capture",
        READY,
        (*g.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, fit.READY, trace.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            stage().capture()
