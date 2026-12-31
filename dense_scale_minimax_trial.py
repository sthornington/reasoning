"""Measure reloaded variable-width deployments on controlled decisions and tool calls."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_exchange_trial as prior
import dense_scale_minimax_pack as d

SCRIPT = Path(__file__)
j, t, c = d.j, prior.t, d.c
TAG, OTHER, FIRST, SECOND, TOOLS = (
    prior.TAG,
    prior.OTHER,
    prior.FIRST,
    prior.SECOND,
    prior.TOOLS,
)
PRIMARY = TAG, OTHER
MODES = (*PRIMARY, FIRST, SECOND, TOOLS)
controller = j.d.previous.isolate(prior.prior.base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
experiment = controller.experiment


@cache
def stage(name):
    if name in prior.EARLY:
        return experiment().panel(name).stage()
    if name not in PRIMARY:
        raise ValueError("Unknown comparison")
    view = j.d.previous.isolate(prior.replay)
    view.t = t if name == TAG else prior.second.other.study()
    view.TAG = name
    return view.build(d, SCRIPT)


def jobs(name):
    from campaign import Work

    mode = TOOLS if name == TOOLS else t.DIRECT
    deps = [d.READY, d.study.TEST, prior.original(name).marker(c.RESET, mode)]
    if name != TAG:
        prev = MODES[MODES.index(name) - 1]
        deps.append(stage(prev).marker(c.RESET))
    if name in prior.EARLY:
        for item in controller.jobs(name):
            if SCRIPT.name not in item.command or not item.key.startswith("entry-"):
                raise ValueError("Changed evaluation")
            yield Work(
                "minimax-" + item.key[6:],
                item.marker,
                item.command,
                tuple(dict.fromkeys((*item.requires, *deps))),
            )
        return
    z = stage(name)
    for m in (*d.ARMS, c.RESET):
        yield Work(
            "minimax-" + name + "-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, name, m),
            tuple(deps),
        )
        deps.append(z.marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name, m = sys.argv[1:]
        z = stage(name)
        if name == TOOLS:
            z.t.tools(m)
        else:
            z.run(m, t.DIRECT)
