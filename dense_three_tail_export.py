"""Generate full answers with physical edits and no special handling of later tokens."""

import sys
from functools import cache
from pathlib import Path

import dense_three_donor_trial as previous
import dense_three_tail_testbed as fresh
import dense_three_tail_trial as mute
from binding_portable import checksum
from dense_action_parent import isolated

fit = fresh.fit
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
CROSS, NEW, TOOLS = PANELS = (previous.CROSS, "replicate", previous.TOOLS)


@cache
def stage(panel):
    if panel not in PANELS:
        raise ValueError("Unexpected repair test")
    z = isolated(previous)
    z.ROOT, z.ORDER, z.PANELS, z.fit = ROOT, fit.ORDER, (panel,), fit
    if panel == NEW:
        z.FRESH, z.fresh = NEW, fresh.panel()
    spec = z.spec
    z.spec = lambda arm: {**spec(arm), "projection": checksum(SCRIPT)}
    run = z.stage()
    if panel == NEW:
        run.CROSS, run.cases = NEW, z.fresh
    check = run.checked

    @cache
    def checked(key, arm, file=None):
        if key != panel:
            raise ValueError("Changed numerical test")
        out = check(key, arm, file)
        if (
            key == CROSS
            and arm in (fit.BASE, fit.ROUTE, fit.WIDE)
            and out[:2] != mute.prior.stage().checked(key, arm)[:2]
        ):
            raise ValueError("Changed baseline file or comparison")
        return out

    run.checked = checked
    return run


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [
        fit.READY,
        previous.control.runner.BUILD,
        fresh.READY if panel == NEW else mute.prior.stage().marker(panel, fit.RESET),
    ]
    for arm in fit.ORDER:
        path = marker(panel, arm)
        yield Work(
            "selector-repair-" + panel + "-" + arm,
            path,
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            stage(panel).sessions().run(arm)
        else:
            stage(panel).run(panel, arm)
