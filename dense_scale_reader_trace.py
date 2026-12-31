"""Record the training inputs to the intact tail on the actual compressed file."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_reader as a
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
t, x, j, c = a.t, a.x, a.j, a.c
ROOT = t.ROOT / "recipient"
ORDER = (c.BASE, c.RESET)


@cache
def stage():
    z = j.d.previous.isolate(t.r)
    z.ROOT = ROOT
    z.TOTAL = x.N
    z.REPEATS = x.DUP
    z.ORDER = ORDER
    z.MODES = ()
    z.SPLITS = ("train",)
    z.origin = SimpleNamespace(inputs=lambda: {"train": x.examples()[: x.N]})
    z.deployment = lambda _: t.d.deployment(x.FIT)

    def cfg(m):
        return {
            "driver": checksum(SCRIPT),
            "native": c.trace.built(),
            "recorder": checksum(t.r.SCRIPT),
            "reader": read(a.READY)["digest"],
            "training": read(x.marker(x.FIT))["digest"],
            "ref": z.deployment(m)[1],
            "mode": m,
        }

    z.config = cfg
    return z


def validate(m):
    z = stage()
    doc = z.checked(m, verify=True)
    x.checked(x.FIT, verify=True)
    n = a.WD * 4
    block = c.trace.stride(c.W)
    with (
        x.marker(x.FIT).with_suffix(".bin").open("rb") as prior,
        z.marker(m).with_suffix(".bin").open("rb") as raw,
    ):
        for i in range(x.N):
            prior.seek(i * x.stride(x.FIT) + 16 * x.width(x.FIT))
            raw.seek(i * block + a.SITE * n)
            if (
                prior.read(n) != raw.read(n)
                or list(c.trace.REC.unpack(prior.read(c.trace.REC.size)))
                != doc["rows"][i]
            ):
                raise ValueError(
                    "Training state or output changed at the decision boundary"
                )
    return doc


def jobs():
    from campaign import Work

    deps = [a.READY, x.marker(x.BACK)]
    for m in ORDER:
        yield Work(
            "scale-reader-train-" + m,
            stage().marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(stage().marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        m = sys.argv[1]
        stage().run(m)
        validate(m)
