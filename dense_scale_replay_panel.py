"""Replay sealed transfer cases on a new set of compact files at unchanged cost."""

from pathlib import Path

import dense_scale_transfer as t
from binding_portable import checksum
from width_study import read

c, j = t.c, t.j
TAG = "transfer"


def build(d, driver):
    previous = t.student()
    z = j.d.previous.isolate(t.r.origin)
    z.s = t.panel()
    z.t = j.d.previous.isolate(t.r.t)
    z.t.WIDE = t.REF
    z.ROOT = d.ROOT / TAG
    z.ORDER = (t.REF, c.BASE, *d.ARMS, c.RESET)
    z.EXTENDED = ()
    z.inputs = previous.inputs
    if len(z.ORDER) != len(set(z.ORDER)):
        raise ValueError("Overlapping references")

    def deployment(m):
        return t.deployment(m) if m in (t.REF, c.BASE, c.RESET) else d.deployment(m)

    z.t.deployment = deployment
    locate = z.marker

    def marker(m, mode=t.DIRECT):
        if m in (t.REF, c.BASE):
            return previous.marker(m, mode)
        return locate(m, mode)

    z.marker = marker
    setup = z.setup

    def config(m, mode):
        old, w, pair = setup(m, mode)
        return (
            {
                **old,
                "study": checksum(driver),
                "transfer": checksum(t.SCRIPT),
                "controller": checksum(Path(__file__)),
                "writes": read(d.READY)["digest"],
            },
            w,
            pair,
        )

    z.setup = config
    check = z.checked

    def checked(m, mode=t.DIRECT, file=None):
        if m in (t.REF, c.BASE):
            return previous.checked(m, mode, file)
        return check(m, mode, file)

    z.checked = checked
    return z


def jobs(d, driver, stage, prefix):
    from campaign import Work

    deps = [d.READY, t.student().marker(c.RESET)]
    for m in (*d.ARMS, c.RESET):
        yield Work(
            prefix + "-" + TAG + "-" + m,
            stage.marker(m),
            (*j.c.d.job().command[:-2], driver.name, TAG, m),
            tuple(deps),
        )
        deps.append(stage.marker(m))
