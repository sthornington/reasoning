"""Record all tokens in ten matched evidence states per development subject."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_span_trial as prev
from binding_portable import checksum

d, t = prev.d, prev.t
src = t.e.trace
ROOT = d.ROOT / "presence"
SCRIPT = Path(__file__)
READY = ROOT / "contexts.json"
N = d.TRAIN * 10


def indices():
    return [40 * i + 10 * (i % 4) + k for i in range(d.TRAIN) for k in range(10)]


@cache
def training():
    data = d.checked()["data"]
    xs = [data[i][0] for i in indices()]
    if (
        len(xs) != N
        or len(set(map(tuple, xs))) != N
        or max(indices()) >= d.N
        or set(map(tuple, xs)) & set(map(tuple, prev.inputs()))
    ):
        raise ValueError("Expected independent development states")
    return xs


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t.f.trace)
    earlier = src.stage()
    z.ROOT, z.READY, z.EXE = ROOT, READY, earlier.EXE
    z.LAYERS, z.built = earlier.LAYERS, earlier.built
    z.REPEATS = (0, 2, 6, 9, 45, 74, 99, 154, 187, 203, 239)
    z.pairs = SimpleNamespace(READY=d.READY, checked=training)
    cfg, check = z.config, z.checked
    z.config = lambda: {**cfg(), "driver": checksum(SCRIPT)}
    z.checked = lambda file=READY: check(file)
    return z


def job():
    from campaign import Work

    return Work(
        "three-presence-capture",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name),
        (d.READY, src.BUILD, t.base.word.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        stage().run()
