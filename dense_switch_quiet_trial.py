"""Replay the suppressed products on the original, shifted and tool panels."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_switch_quiet as h
import dense_switch_repeat as x
from binding_portable import checksum

v, c, j = x.v, x.c, x.j
SCRIPT = Path(__file__)
FIRST, SECOND, TOOLS = "initial", "repeat", v.TOOLS
MODES = (FIRST, SECOND, TOOLS)
FILES = (*h.MODES[1:], c.RESET)


@cache
def panel(which):
    if which not in MODES:
        raise ValueError("Unknown panel")
    if which == TOOLS:
        return panel(FIRST)
    b = j.d.previous.isolate(v)
    b.r = SimpleNamespace(READY=h.READY, MODES=h.MODES[1:], deployment=h.deployment)
    b.ROOT = h.ROOT / which
    if which == SECOND:
        b.old = x.student()
    old = b.stamp

    def stamp():
        return {**old(), "quiet": checksum(SCRIPT), "quiet_panel": which}

    b.stamp = stamp
    z = b.stage()
    z.s = b.old.s
    z.inputs = b.old.inputs
    return b


def jobs(which):
    from campaign import Work

    mode = v.TOOLS if which == TOOLS else v.SHORT
    b = panel(which)
    for m in FILES:
        deps = [h.READY, b.marker(c.BASE, mode), b.old.marker(c.RESET)]
        if which == TOOLS:
            deps.extend(panel(k).marker(c.RESET) for k in (FIRST, SECOND))
        if m == c.RESET:
            deps.extend(b.marker(k, mode) for k in FILES[:-1])
        yield Work(
            "forms-quiet-" + which + "-" + m,
            b.marker(m, mode),
            (*j.c.d.job().command[:-2], SCRIPT.name, which, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        trial = panel(which).stage()
        if which == TOOLS:
            trial.t.tools(m)
        else:
            trial.run(m, v.SHORT)
