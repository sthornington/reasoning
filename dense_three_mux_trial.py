"""Run each gate and value edit against numerical, independent and tool controls."""

import sys
from functools import cache
from pathlib import Path

import dense_three_donor_trial as donor
import dense_three_mux_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated

ROOT = fit.ROOT / "eval"
SCRIPT = Path(__file__)
control = donor.control
CROSS, FRESH, TOOLS = PANELS = (donor.CROSS, donor.FRESH, donor.TOOLS)


@cache
def stage():
    z = isolated(donor)
    z.fit, z.ROOT, z.ORDER = fit, ROOT, fit.ORDER
    z.deployment = fit.deployment
    z.head = lambda arm: control.prior.HEAD
    original = z.spec
    z.spec = lambda arm: {**original(arm), "selector": checksum(SCRIPT)}
    run = z.stage()
    original_check = run.checked

    @cache
    def checked(panel, arm, file=None):
        result = original_check(panel, arm, file)
        if (
            panel == FRESH
            and arm == fit.BASE
            and result[:2] != donor.stage().checked(panel, arm)[:2]
        ):
            raise ValueError("Changed replication baseline")
        return result

    run.checked = checked
    return run


def jobs(panel):
    from campaign import Work

    if panel not in PANELS:
        raise ValueError("Unknown selection trial")
    ref = (
        donor.stage().marker(FRESH, fit.RESET)
        if panel == FRESH
        else control.marker(panel, fit.RESET)
    )
    deps = [fit.READY, control.runner.BUILD, ref]
    for arm in fit.ORDER:
        path = stage().marker(panel, arm)
        yield Work(
            "record-selector-" + panel + "-" + arm,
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
            stage().sessions().run(arm)
        else:
            stage().run(panel, arm)
