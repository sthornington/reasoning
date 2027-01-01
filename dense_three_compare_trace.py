"""Capture only the two training layers needed by the comparison and selection heads."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_compare as cases
from binding_portable import checksum
from width_study import read

base = cases.base
f = base.f
ROOT = cases.ROOT
SCRIPT = Path(__file__)
BUILD = ROOT / "native.json"
READY = ROOT / "capture.json"


def training_ids():
    return [q for q, _, _ in cases.train()]


@cache
def stage():
    x = f.p.tr.trial.isolate(f.trace)
    x.ROOT, x.EXE, x.BUILD, x.READY = ROOT, ROOT / "capture", BUILD, READY
    x.LAYERS = (0, 12)
    x.REPEATS = (0, 15, 95, 96, 121, 205, 287)
    x.pairs = SimpleNamespace(READY=cases.READY, checked=training_ids)
    generate = x.program
    original = x.spec

    def program():
        text = generate()
        for old, new in (
            ("i<6;i++", "i<2;i++"),
            ("bridge.depth==6", "bridge.depth==2"),
        ):
            if text.count(old) != 1:
                raise ValueError("Unknown capture code")
            text = text.replace(old, new)
        return text

    def spec():
        return {
            **original(),
            "training": checksum(SCRIPT),
            "cases": read(cases.READY)["digest"],
        }

    x.program = program
    x.spec = spec
    # The imported functions bound default paths when the module was loaded.
    built, checked = x.built, x.checked
    x.built = lambda file=BUILD: built(file)
    x.checked = lambda file=READY: checked(file)
    return x


def jobs():
    from campaign import Work

    yield cases.job()
    yield Work(
        "compare-capture-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (f.trace.p.d.BUILD, cases.READY),
    )
    yield Work(
        "compare-capture",
        READY,
        (*cases.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, cases.READY, base.word.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            stage().run()
