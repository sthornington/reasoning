"""Localize numerical differences after expanding a rank-four adapter with a zero update."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_factor_trial as t
from binding_portable import checksum
from width_study import read

d, c = t.d, t.c
tr = d.tr
SCRIPT = Path(__file__)
ROOT = d.ROOT / "arithmetic"
ORDER = (d.ZERO, c.RESET)


def deployment(m):
    if m == d.ZERO:
        return d.deployment(m)
    if m in (c.BASE, c.RESET):
        return tr.deployment(d.SOURCE)
    raise ValueError("Unregistered rank control")


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "reference": tr.config(d.SOURCE),
        "which": m,
        "deployment": deployment(m)[1],
        "export": read(d.READY)["digest"],
        "old": read(tr.stage().marker(d.SOURCE))["digest"],
    }


@cache
def stage():
    z = tr.j.d.previous.isolate(tr.r)
    z.ROOT = ROOT
    z.ORDER = (c.BASE, *ORDER)
    z.MODES = (d.ZERO,)
    z.TOTAL = tr.TOTAL
    z.REPEATS = tr.stage().REPEATS
    z.SPLITS = tr.stage().SPLITS
    z.origin = SimpleNamespace(inputs=tr.inputs)
    z.config = config
    z.deployment = deployment
    old = z.checked

    def checked(m, file=None, verify=False):
        if m == c.BASE:
            return tr.stage().checked(d.SOURCE, file, verify)
        return old(m, file, verify)

    z.checked = checked
    return z


def jobs():
    from campaign import Work

    deps = [
        d.READY,
        tr.stage().marker(d.SOURCE),
        *(t.stage(k).marker(c.RESET) for k in tr.trial.PRIMARY),
    ]
    for m in ORDER:
        marker = stage().marker(m)
        yield Work(
            "factor-null-" + m,
            marker,
            (*tr.j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(sys.argv[1])
