"""Record the student's block 13 inputs on the earlier crossed teacher panel only."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_crossed_thinking as long
import dense_three_relearn_trial as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
parent = earlier.fitted.cap
data = long.data
ROOT = parent.ROOT / "both-records"
CUTS = ("spared26", "spared53")
N = data.N
EXE, BUILD = ROOT / "observe", ROOT / "native.json"


def program():
    code = parent.original.program()
    bound = "rows>=1 && rows<=1440"
    if code.count(bound) != 1:
        raise ValueError("Unknown calibration recorder")
    count = N + len(parent.ref.t.b.d.source.repeats(N))
    return code.replace(bound, f"rows=={count}")


@cache
def recorder():
    z = isolated(parent.ref)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    return z.instrument()


def build_job():
    from campaign import Work

    return Work(
        "twin-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (parent.original.BUILD,),
    )


def marker(cut):
    if cut not in CUTS:
        raise ValueError("Unknown physical effect")
    return ROOT / (cut + ".json")


def config(cut):
    return {
        **parent.config(cut),
        "script": checksum(SCRIPT),
        "parent": checksum(parent.SCRIPT),
        "native": recorder().built(),
        "inputs": digest(data.checked()),
        "source": read(data.READY)["digest"],
        "base": read(earlier.marker(earlier.CROSS, cut, earlier.RESET))["digest"],
        "direct": read(data.DEST)["digest"],
        "thinking": read(long.DEST)["digest"],
    }


@cache
def stage(cut):
    z = isolated(parent.ref)
    z.ROOT, z.READY, z.EXE, z.SCRIPT = ROOT, marker(cut), EXE, SCRIPT
    z.N = N
    z.REPEATS = z.t.b.d.source.repeats(N)
    z.data = SimpleNamespace(
        TRAIN=parent.data.TRAIN, checked=lambda: {parent.data.TRAIN: data.checked()}
    )
    z.config = lambda: config(cut)
    z.logic = parent.stage(cut).logic
    check = z.checked
    z.checked = lambda file=z.READY: check(file)
    return z


def job(cut):
    from campaign import Work

    return Work(
        "twin-measure-" + cut,
        marker(cut),
        (*parent.ref.t.j.c.d.job().command[:-2], SCRIPT.name, cut),
        (
            parent.marker(cut),
            BUILD,
            data.READY,
            data.DEST,
            long.DEST,
            earlier.marker(earlier.CROSS, cut, earlier.RESET),
        ),
    )


def run(cut):
    ROOT.mkdir(exist_ok=True, parents=True)
    if cut == "build":
        recorder().build()
        recorder().built()
        return
    if not marker(cut).exists():
        with parent.trial.trial.active(cut):
            stage(cut).run()
    stage(cut).checked()
    print("Verified earlier crossed inputs", cut, N)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        run(name)
