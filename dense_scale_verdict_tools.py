"""Verify autonomous tool use after teacher fitting on internal decision positions."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_scale_operator_trial as parent
import dense_scale_verdict_trial as trial

fit, w, j, c = trial.fit, trial.w, trial.j, trial.v.c
SCRIPT = Path(__file__)
ROOT = trial.ROOT / "tools"
TOOLS, PANELS = parent.TOOLS, parent.PANELS
ARMS = (fit.ZERO, fit.TEACH, fit.TIE)


def deployment(m):
    if m in (c.BASE, c.RESET):
        return parent.d.deployment(m)
    if m not in ARMS:
        raise ValueError("Unknown transfer")
    return fit.deployment(m)


d = SimpleNamespace(
    ROOT=ROOT, READY=fit.READY, c=c, j=j, f=fit.d.f, ARMS=ARMS, deployment=deployment
)
controller = parent.isolate(parent.source.prior.prior.base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
experiment = controller.experiment


def stage(name):
    return experiment().panel(name).stage()


def jobs():
    from campaign import Work

    deps = [fit.READY, trial.writer.marker(w.WRITE, fit.RELOAD)]
    for name in PANELS:
        deps.append(parent.previous.stage(name).marker(c.RESET))
        for item in controller.jobs(name):
            if SCRIPT.name not in item.command or not item.key.startswith("entry-"):
                raise ValueError("Different tool test")
            yield Work(
                "proposal-" + item.key[6:],
                item.marker,
                item.command,
                tuple(dict.fromkeys((*deps, *item.requires))),
            )
        deps.append(stage(name).marker(c.RESET))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name, m = sys.argv[1:]
        panel = stage(name)
        if m in (fit.ZERO, c.RESET) and panel.t.deployment(m) != parent.previous.stage(
            name
        ).t.deployment(m):
            raise ValueError("Baseline changed")
        if name == TOOLS:
            panel.t.tools(m)
        else:
            panel.run(m, parent.source.t.DIRECT)
