"""Check matched command corrections on the comparison, transfer and tool panels."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_command_fit as d
import dense_scale_cut_trial as previous
import dense_scale_replay_panel as replay

SCRIPT = Path(__file__)
controller = d.j.d.previous.isolate(previous)
controller.d = d
controller.SCRIPT = SCRIPT
experiment = controller.experiment
MODES = (replay.TAG, *previous.MODES)


@cache
def sealed():
    return replay.build(d, SCRIPT)


def jobs(which):
    from campaign import Work

    if which == replay.TAG:
        yield from replay.jobs(d, SCRIPT, sealed(), "command")
        return
    for item in controller.jobs(which):
        yield Work("command-" + item.key, item.marker, item.command, item.requires)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        if which == replay.TAG:
            sealed().run(m, replay.t.DIRECT)
        else:
            stage = experiment().panel(which).stage()
            if which == previous.prior.TOOLS:
                stage.t.tools(m)
            else:
                stage.run(m, previous.prior.v.SHORT)
