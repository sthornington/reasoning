"""Replay two fixed comparison draws and autonomous tool use on real narrow files."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_pack as d
import dense_switch_quiet_trial as prior
from binding_portable import checksum

SCRIPT = Path(__file__)
MODES = prior.MODES


@cache
def experiment():
    z = d.j.d.previous.isolate(prior)
    z.h = SimpleNamespace(
        ROOT=d.ROOT, READY=d.READY, MODES=("full", *d.ARMS), deployment=d.deployment
    )
    z.FILES = (*d.ARMS, d.c.RESET)
    z.SCRIPT = SCRIPT
    original = z.panel

    @cache
    def panel(which):
        b = original(which)
        if which != z.TOOLS:
            old = b.stamp

            def stamp():
                return {**old(), "controller": checksum(prior.SCRIPT)}

            b.stamp = stamp
        return b

    z.panel = panel
    return z


def jobs(which):
    from campaign import Work

    for a in experiment().jobs(which):
        yield Work(
            a.key.replace("forms-quiet", "scale"),
            a.marker,
            a.command,
            (*a.requires, d.f.TEST),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        trial = experiment().panel(which).stage()
        if which == prior.TOOLS:
            trial.t.tools(m)
        else:
            trial.run(m, prior.v.SHORT)
