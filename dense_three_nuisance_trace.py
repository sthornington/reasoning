"""Collect the frozen layer inputs on the five matched shelf conditions."""

from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_inventory as x
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, j = x.c, x.j
tr, m = c.tr, c.m
ROOT = x.ROOT / "nuisance"
SCRIPT = Path(__file__)


def inputs():
    return {x.s.TEST: x.ids()}


def config(model):
    return {
        "driver": checksum(SCRIPT),
        "panel": read(x.SEAL)["digest"],
        "questions": digest(x.questions()),
        "prefixes": digest(inputs()),
        "capture": checksum(tr.r.SCRIPT),
        "base": tr.deployment(model)[1],
        "engine": tr.c.trace.built(),
        "replication": read(x.marker(x.b.RESET))["digest"],
    }


@cache
def stage():
    z = j.d.previous.isolate(tr.r)
    z.ORDER = (m.MODEL,)
    z.SPLITS = (x.s.TEST,)
    z.ROOT, z.TOTAL = ROOT, x.N
    z.REPEATS = tuple(range(0, z.TOTAL, 24))
    z.config, z.deployment = config, tr.deployment
    z.origin = SimpleNamespace(inputs=inputs)
    return z


def marker():
    return stage().marker(m.MODEL)


def states():
    import numpy as np

    z = stage()
    doc = z.checked(m.MODEL, verify=True)
    size = tr.f.W * m.capture.SITES + m.capture.OUTPUTS
    raw = np.memmap(
        marker().with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(x.N + len(z.REPEATS), size),
    )[: x.N]
    if (
        not np.array_equal(raw[:, -m.capture.OUTPUTS :], doc["rows"])
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Invalid inventory states")
    return raw[:, : -m.capture.OUTPUTS].reshape(x.N, m.capture.SITES, tr.f.W)


def job():
    from campaign import Work

    return Work(
        "three-shelf-trace",
        marker(),
        (*j.c.d.job().command[:-2], SCRIPT.name, "trace"),
        (x.marker(x.b.RESET), tr.stage().marker(m.MODEL)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(m.MODEL)
