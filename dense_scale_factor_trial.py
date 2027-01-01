"""Dispatch the two transfer draws and the original comparison panels with their own references."""

import sys
from pathlib import Path
from types import SimpleNamespace

import dense_scale_factor_primary as direct

d, source, c, t, j = direct.d, direct.source, direct.c, direct.t, direct.j
MODES, TOOLS = direct.MODES, direct.TOOLS
SCRIPT = Path(__file__)


def deployment(m):
    if m in (c.BASE, c.RESET):
        return source.d.deployment(m)
    return d.deployment(m)


# Keep the exact original driver for the completed transfer draws. The two
# original panels and the tools use another baseline, checked in a fresh tree.
secondary = SimpleNamespace(
    ROOT=d.ROOT / "original",
    READY=d.READY,
    ARMS=d.ARMS,
    c=c,
    j=j,
    f=d.f,
    deployment=deployment,
)
controller = j.d.previous.isolate(source.prior.prior.base)
controller.d = controller.controller.d = secondary
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
experiment = controller.experiment


def stage(name):
    if name in source.PRIMARY:
        return direct.stage(name)
    return experiment().panel(name).stage()


def jobs():
    from campaign import Work

    previous = [d.READY, d.HELD]
    for name in MODES:
        test = stage(name)
        parent = source.stage(name)
        deps = [*previous, parent.marker(c.RESET)]
        if name in source.PRIMARY:
            for m in (*d.ARMS, c.RESET):
                marker = test.marker(m)
                yield Work(
                    "factor-file-" + name + "-" + m,
                    marker,
                    (*j.c.d.job().command[:-2], SCRIPT.name, name, m),
                    tuple(deps),
                )
                deps.append(marker)
        else:
            for item in controller.jobs(name):
                if SCRIPT.name not in item.command or not item.key.startswith("entry-"):
                    raise ValueError("Wrong controller")
                yield Work(
                    "factor-file-" + item.key[6:],
                    item.marker,
                    item.command,
                    tuple(dict.fromkeys((*deps, *item.requires))),
                )
        previous.append(test.marker(c.RESET))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        name, m = sys.argv[1:]
        view = stage(name)
        if (
            m == c.RESET
            and view.t.deployment(m)[1] != source.stage(name).t.deployment(m)[1]
        ):
            raise ValueError("Panel reference mismatch")
        if name == TOOLS:
            view.t.tools(m)
        else:
            view.run(m, t.DIRECT)
