"""Capture only the compact residual stream used to address records."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_binding_trace as source
import dense_three_identifier as probe
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

t, trial = probe.t, probe.trial
SCRIPT = Path(__file__)
ROOT = probe.ROOT / "transfer"
BUILD, READY = ROOT / "native.json", ROOT / "contexts.json"


@cache
def inputs():
    doc = source.data.checked()
    seq = source.training()
    novel = set(probe.study.data.checked()["novel"])
    names = set(doc["names"][:36])
    if len(seq) != 216 or names & (
        novel | source.data.excluded() | set(doc["names"][36:])
    ):
        raise ValueError("Overlapping development subjects")
    return seq


@cache
def stage():
    z = isolated(t.f.trace)
    z.ROOT, z.BUILD, z.READY, z.EXE = ROOT, BUILD, READY, ROOT / "observe"
    z.pairs = SimpleNamespace(READY=source.data.READY, checked=inputs)
    z.LAYERS, z.REPEATS = (12,), source.stage().REPEATS
    z.word = SimpleNamespace(
        PLUS=probe.parent.BASE, deployment=lambda _: trial.deployment()
    )
    generate, spec, config, built, checked = (
        z.program,
        z.spec,
        z.config,
        z.built,
        z.checked,
    )

    def program():
        text = generate()
        for a, b in (("i<6;i++", "i<1;i++"), ("bridge.depth==6", "bridge.depth==1")):
            if text.count(a) != 1:
                raise ValueError("Unexpected trace")
            text = text.replace(a, b)
        return text

    z.program = program
    z.spec = lambda: {**spec(), "source": checksum(SCRIPT)}
    z.config = lambda: {
        **config(),
        "driver": checksum(SCRIPT),
        "parent": read(source.READY)["digest"],
        "queries": digest(inputs()),
    }
    z.built = lambda file=BUILD: built(file)
    z.checked = lambda file=READY: checked(file)
    return z


def jobs():
    from campaign import Work

    yield Work(
        "key-transfer-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (source.READY, probe.BUILD),
    )
    yield Work(
        "key-transfer-capture",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, probe.marker(probe.SESSIONS), source.READY, probe.study.data.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            stage().run()
