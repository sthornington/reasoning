"""Re-open the fixed physical student for separate single-record calibration prompts."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_alphabet_trial as previous
import dense_three_relearn_fit as donor
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cap = previous.cap
ROOT = previous.fit.ROOT / "single"
parent = cap.parent
data = parent.data


def marker(c):
    if c not in cap.CUTS:
        raise ValueError("Unknown cut")
    return ROOT / (c + ".json")


@cache
def inputs():
    seq = data.checked()[data.TRAIN]
    base = set(map(tuple, seq))
    if len(base) != parent.ref.N or len(seq) != len(base):
        raise ValueError("Unexpected single-record design")
    for rows in (
        previous.fresh.checked(),
        previous.words.data.checked(),
        *(cap.inputs(p) for p in cap.PANELS),
    ):
        if not base.isdisjoint(map(tuple, rows)):
            raise ValueError("Overlap with transfer, command or prior prompts")
    return seq


def config(c):
    return {
        "script": checksum(SCRIPT),
        "single": read(data.READY)["digest"],
        "input": digest(inputs()),
        "model": {
            "file": cap.export.checked()["files"][c],
            "head": checksum(parent.head()),
        },
        "native": parent.original.stage().instrument().built(),
        "cut": c,
        "drivers": [
            checksum(m.SCRIPT)
            for m in (parent, cap, parent.ref, cap.physical, cap.export)
        ],
    }


@cache
def stage(c):
    z = isolated(parent.ref)
    z.SCRIPT, z.READY = SCRIPT, marker(c)
    z.ROOT, z.EXE = ROOT, parent.original.EXE
    z.data = SimpleNamespace(TRAIN=data.TRAIN, checked=lambda: {data.TRAIN: inputs()})
    z.config = lambda: config(c)
    z.logic = SimpleNamespace(
        compact=SimpleNamespace(deployment=lambda: cap.runner().deployment(c)),
        fit=SimpleNamespace(path=lambda _: parent.head()),
        MODEL=c,
    )
    check = z.checked
    z.checked = lambda file=z.READY: check(file)
    return z


def run(c):
    ROOT.mkdir(exist_ok=True, parents=True)
    z = stage(c)
    if not z.READY.exists():
        with cap.runner().active(c):
            z.run()
    z.checked()
    print("Verified single-record training states and repeats", c, z.N, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "blend-capture-" + c,
        marker(c),
        (*cap.twin.job(cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (
            data.READY,
            previous.fresh.READY,
            previous.words.data.READY,
            parent.original.BUILD,
            cap.export.READY,
            previous.marker(c, previous.REPLAY),
            donor.teacher.READY,
        ),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
