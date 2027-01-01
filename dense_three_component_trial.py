"""Hold the gate, command head, depth and parameter count fixed across component edits."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_component_fit as fit
import dense_three_crossed_trial as crossed
import dense_three_mode_trial as base
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
REPLAY, CROSS, TOOLS = PANELS = (base.PANEL, crossed.PANEL, base.TOOLS)


def original(panel):
    if panel == CROSS:
        return crossed.marker(fit.BASE)
    return base.marker(panel, fit.BASE)


@cache
def experiment(panel):
    if panel not in PANELS:
        raise ValueError("Unknown component trial")
    z = isolated(base)
    z.fit, z.ROOT, z.PANEL, z.SCRIPT = fit, ROOT, panel, SCRIPT
    if panel != TOOLS:
        z.fresh = SimpleNamespace(
            repair=base.fresh.repair,
            READY=crossed.cases.READY if panel == CROSS else base.fresh.READY,
            marker=lambda a: original(panel),
            requests=crossed.requests if panel == CROSS else base.fresh.requests,
        )
    seal = z.seal
    z.seal = lambda: {
        **seal(),
        "reused": checksum(base.SCRIPT),
        "cross": checksum(crossed.SCRIPT),
    }
    return z


def marker(panel, arm):
    return experiment(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, original(panel), base.prior.runner.BUILD]
    if panel == CROSS:
        deps.extend((crossed.cases.DEST, crossed.marker(fit.RESET)))
    else:
        deps.extend((base.fresh.DEST, base.marker(panel, fit.RESET)))
    if panel == TOOLS:
        deps.append(marker(REPLAY, fit.RESET))
    for arm in fit.ORDER:
        dest = marker(panel, arm)
        yield Work(
            "component-" + panel + "-" + arm,
            dest,
            (*base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        z = experiment(panel)
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
            z.evidence().stage(True).run(arm)
        else:
            z.stage().run(panel, arm)
