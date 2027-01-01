"""Capture development contexts with the exact existing 19-block binary."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_binding_cases as data
from binding_portable import checksum

t, j, src = data.t, data.j, data.t.e.trace
SCRIPT = Path(__file__)
READY = data.ROOT / "states.json"


@cache
def training():
    rows = data.checked()["rows"]
    return [x for x, _ in rows[: data.TRAIN]]


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t.f.trace)
    earlier = src.stage()
    z.ROOT, z.READY, z.EXE = data.ROOT, READY, earlier.EXE
    z.LAYERS, z.built = earlier.LAYERS, earlier.built
    z.REPEATS = (0, 1, 61, 92, 119, 171, 201, 215)
    z.pairs = SimpleNamespace(READY=data.READY, checked=training)
    config, checked = z.config, z.checked
    z.config = lambda: {**config(), "script": checksum(SCRIPT)}
    z.checked = lambda file=READY: checked(file)
    return z


def jobs():
    from campaign import Work

    yield data.job()
    yield Work(
        "binding-trace",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name),
        (data.READY, src.BUILD, t.base.word.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run()
