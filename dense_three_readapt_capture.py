"""Read block 13 again after the physical cuts, using only the existing training inputs."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_absorb_trial as physical
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
export, runner = physical.export, physical.engine
selector = physical.fit.selector
basis = selector.basis
earlier, mixed = basis.old.inputs, basis.inputs
twin = basis.old.src.cap
parent = twin.parent
ROOT = export.ROOT / "readapt"
CUTS = ("plain80", "plain106")
GUARD, FIRST = "commands", "first"
VIEWS = (FIRST, earlier.SHIFT, *mixed.PANELS)
PANELS = (GUARD, *VIEWS)


def marker(c, p):
    if c not in CUTS or p not in PANELS:
        raise ValueError("Unknown cut or prompt set")
    return ROOT / c / (p + ".json")


@cache
def inputs(p):
    if p == GUARD:
        seq = parent.inputs()[-96:]
    elif p == FIRST:
        seq = twin.data.checked()
    elif p == earlier.SHIFT:
        seq = earlier.instrument().inputs(p)
    elif p in mixed.PANELS:
        seq = mixed.instrument().inputs(p)
    else:
        raise ValueError("Unknown panel")
    if len(seq) != (96 if p == GUARD else twin.N) or len(set(map(tuple, seq))) != len(
        seq
    ):
        raise ValueError("Unexpected training histories")
    return seq


def validate_inputs():
    training = set()
    for p in PANELS:
        batch = set(map(tuple, inputs(p)))
        if batch & training:
            raise ValueError("Repeated training prefixes")
        training.update(batch)
    if not training.isdisjoint(map(tuple, physical.words.data.checked())):
        raise ValueError("Overlapping evaluation histories")


def config(c, p):
    ref = export.checked()["files"][c]
    source = {
        GUARD: parent.original.READY,
        FIRST: twin.data.READY,
        earlier.SHIFT: earlier.READY,
    }.get(p, mixed.READY)
    return {
        "script": checksum(SCRIPT),
        "export": read(export.READY)["digest"],
        "input": digest(inputs(p)),
        "source": read(source)["digest"],
        "model": {"file": ref, "head": checksum(parent.head())},
        "native": (
            parent.original.stage().instrument() if p == GUARD else twin.recorder()
        ).built(),
        "drivers": [
            checksum(m.SCRIPT) for m in (parent, parent.ref, twin, physical, export)
        ],
        "panel": p,
        "cut": c,
    }


@cache
def stage(c, p):
    z = isolated(parent.ref)
    z.SCRIPT, z.READY = SCRIPT, marker(c, p)
    z.ROOT, z.EXE = z.READY.parent, (parent.original.EXE if p == GUARD else twin.EXE)
    z.N = 96 if p == GUARD else twin.N
    z.REPEATS = z.t.b.d.source.repeats(z.N)
    z.data = SimpleNamespace(TRAIN=p, checked=lambda: {p: inputs(p)})
    z.config = lambda: config(c, p)
    z.logic = SimpleNamespace(
        compact=SimpleNamespace(deployment=lambda: runner().deployment(c)),
        fit=SimpleNamespace(path=lambda _: parent.head()),
        MODEL=c,
    )
    check = z.checked
    z.checked = lambda file=z.READY: check(file)
    return z


def run(c):
    validate_inputs()
    initial = export.checked()["files"][c]
    marker(c, GUARD).parent.mkdir(parents=True, exist_ok=True)
    with runner().active(c):
        for p in PANELS:
            z = stage(c, p)
            z.run()
            z.checked()
            print("Verified training capture", c, p, z.N, flush=True)
    if initial != export.checked()["files"][c]:
        raise ValueError("Changed student")


def jobs():
    from campaign import Work

    for c in CUTS:
        yield Work(
            "readapt-capture-" + c,
            marker(c, PANELS[-1]),
            (*twin.job(twin.CUTS[0]).command[:-2], SCRIPT.name, c),
            (
                export.READY,
                twin.BUILD,
                parent.original.BUILD,
                physical.words.data.READY,
                twin.data.READY,
                earlier.READY,
                mixed.READY,
                physical.marker(physical.PANELS[0], physical.RESET),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
