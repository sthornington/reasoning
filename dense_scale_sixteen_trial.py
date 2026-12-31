"""Run the smaller-group files with fixed prompts, budgets and tool access."""

import sys
from pathlib import Path

import dense_scale_entry_trial as base
import dense_scale_sixteen_pack as d

SCRIPT = Path(__file__)
t, c, j = base.t, d.c, d.j
controller = j.d.previous.isolate(base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
sealed, experiment = controller.sealed, controller.experiment
TAG = base.replay.TAG
FIRST, SECOND, TOOLS = base.previous.MODES
MODES = (TAG, FIRST, SECOND, TOOLS, t.LONG)


def prepare():
    from campaign import Work

    cpu = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--sixteen-fit")
    yield Work("sixteen-fit", d.fit.READY, (*cpu, "fit"), (d.f.READY, d.d.READY))
    yield Work("sixteen-held", d.fit.HELD, (*cpu, "held"), (d.fit.READY, d.f.TEST))
    yield Work(
        "sixteen-export",
        d.READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--sixteen-pack"),
        (d.fit.READY,),
    )


def jobs(mode):
    from campaign import Work

    if mode not in MODES:
        raise ValueError("Unknown subblock trial")
    for item in controller.jobs(mode):
        if not item.key.startswith("entry-") or SCRIPT.name not in item.command:
            raise ValueError("Wrong controller")
        yield Work(
            "sixteen-" + item.key[6:],
            item.marker,
            item.command,
            (*item.requires, d.fit.HELD),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        if mode in (TAG, t.LONG):
            sealed().run(m, t.LONG if mode == t.LONG else t.DIRECT)
        elif mode == TOOLS:
            experiment().panel(mode).stage().t.tools(m)
        elif mode in (FIRST, SECOND):
            experiment().panel(mode).stage().run(m, t.DIRECT)
        else:
            raise ValueError("Unknown subblock stage")
