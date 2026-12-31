"""Measure autonomous generation after compiling the first-position intervention."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_cut_trial as previous
import dense_scale_entry_fit as d
import dense_scale_replay_panel as replay
from width_study import read

SCRIPT = Path(__file__)
t, j, c = replay.t, d.j, d.c
controller = j.d.previous.isolate(previous)
controller.d = d
controller.SCRIPT = SCRIPT
experiment = controller.experiment
MODES = (replay.TAG, *previous.MODES)


@cache
def sealed():
    v = replay.build(d, SCRIPT)
    v.EXTENDED = v.ORDER
    base_setup = v.setup

    def setup(m, mode):
        cfg, width, paths = base_setup(m, mode)
        if mode == t.LONG:
            cfg["same_prompts"] = read(t.student().marker(c.RESET, mode))["digest"]
            cfg["direct_checked"] = read(v.marker(c.RESET))["digest"]
        return cfg, width, paths

    v.setup = setup
    return v


def jobs(which):
    from campaign import Work

    if which == replay.TAG:
        yield from replay.jobs(d, SCRIPT, sealed(), "entry")
        return
    if which == t.LONG:
        v = sealed()
        deps = [d.READY, t.student().marker(c.RESET, t.LONG), v.marker(c.RESET)]
        for m in (*d.ARMS, c.RESET):
            yield Work(
                "entry-reserve-" + m,
                v.marker(m, which),
                (*j.c.d.job().command[:-2], SCRIPT.name, which, m),
                tuple(deps),
            )
            deps.append(v.marker(m, which))
        return
    for item in controller.jobs(which):
        yield Work("entry-" + item.key, item.marker, item.command, item.requires)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        if which in (replay.TAG, t.LONG):
            sealed().run(m, t.LONG if which == t.LONG else t.DIRECT)
        else:
            stage = experiment().panel(which).stage()
            if which == previous.prior.TOOLS:
                stage.t.tools(m)
            else:
                stage.run(m, previous.prior.v.SHORT)
