"""Deploy prefix-conserving rows with no control signal during generation."""

import sys
from functools import cache
from pathlib import Path

import dense_three_key_trial as previous
import dense_three_prefix_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
DIRECT, TOOLS = previous.DIRECT, previous.TOOLS


@cache
def stage():
    z = isolated(previous)
    z.ROOT, z.fit, z.EXEC = fit.ROOT, fit, fit.ORDER
    z.inputs = previous.inputs
    spec = z.spec
    z.spec = lambda arm: {**spec(arm), "extension": checksum(SCRIPT)}
    return z


def jobs(panel):
    from campaign import Work

    if panel not in (TOOLS, DIRECT):
        raise ValueError("Unregistered selector panel")
    z = stage()
    prerequisites = [
        fit.READY,
        z.paired.BUILD,
        z.older.stage().marker(z.probe.parent.RESET),
    ]
    if panel == TOOLS:
        prerequisites.append(previous.sessions().marker(fit.RESET))
    else:
        prerequisites.append(previous.marker(fit.RESET))
    for arm in fit.ORDER:
        marker = z.sessions().marker(arm) if panel == TOOLS else z.marker(arm)
        yield Work(
            "selector-prefix-" + panel + "-" + arm,
            marker,
            (*z.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(prerequisites),
        )
        prerequisites.append(marker)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (fit.ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
            stage().sessions().run(arm)
        elif panel == DIRECT:
            stage().run(arm)
        else:
            raise ValueError("Unknown prefix trial")
