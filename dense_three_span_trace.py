"""Final feed-forward activations for varied command arguments, development only."""

from functools import cache
from pathlib import Path

import dense_three_span as data
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, g = data.t, data.refit.g
ROOT = data.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "features.json"
N = 2064
REPEATS = tuple(range(0, N, 48))


@cache
def inputs():
    doc = data.checked()
    seq = [x for x, _ in doc["data"][: data.N]] + [s for _, _, s in data.train(doc)]
    held = [x for x, _ in doc["data"][data.N :]]
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or set(map(tuple, seq)) & set(map(tuple, held + t.inputs()))
        or N + len(REPEATS) > 2200
        or max(map(len, seq)) >= 488
    ):
        raise ValueError("Overlapping histories")
    return seq


def config():
    return {
        "driver": checksum(SCRIPT),
        "base": checksum(g.SCRIPT),
        "inputs": digest(inputs()),
        "forms": read(data.READY)["digest"],
        "runner": g.d.built(),
        "model": t.base.word.deployment(t.base.word.PLUS)[1],
        "vector": t.b.checked_files()["vectors"][
            t.base.word.deployment(t.base.word.PLUS)[3]
        ],
    }


@cache
def stage():
    x = t.f.p.tr.trial.isolate(g)
    x.ROOT, x.READY, x.N, x.REPEATS = ROOT, READY, N, REPEATS
    x.inputs, x.config = inputs, config
    verify = x.checked
    x.checked = lambda file=READY: verify(file)
    return x


def jobs():
    from campaign import Work

    yield data.job()
    yield Work(
        "span-capture",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (data.READY, g.d.BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run()
