"""Independent execution and pointer audits of a shared answer direction."""

import sys
from functools import cache
from pathlib import Path

import dense_three_axis_fit as fit
import dense_three_prefix_lock as source
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
TOOLS, DIRECT, LOCK = source.trial.TOOLS, source.trial.DIRECT, "lock"


@cache
def trials():
    z = isolated(source.trial)
    z.fit = fit
    engine = z.stage()
    spec = engine.spec
    engine.spec = lambda arm: {**spec(arm), "axis": checksum(SCRIPT)}
    return z


@cache
def replays():
    z = isolated(source)
    z.fit, z.trial = fit, trials()
    engine = z.study()
    config = engine.config
    engine.config = lambda arm: {**config(arm), "axis": checksum(SCRIPT)}
    return z


def jobs(panel):
    from campaign import Work

    tasks = replays().jobs() if panel == LOCK else trials().jobs(panel)
    for task in tasks:
        arm = task.command[-1]
        yield Work(
            "selector-axis-" + panel + "-" + arm,
            task.marker,
            (*fit.key.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            task.requires,
        )


def run(panel, arm):
    if panel == LOCK:
        z = replays().study()
        z.ROOT.mkdir(parents=True, exist_ok=True)
        z.stage(arm).run(z.PANEL)
    elif panel == TOOLS:
        (fit.ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
        trials().stage().sessions().run(arm)
    elif panel == DIRECT:
        trials().stage().run(arm)
    else:
        raise ValueError("Unregistered experiment")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
