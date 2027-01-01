"""Reopen the value edits for ordinary, single-prompt generation and independent tools."""

import sys
from functools import cache
from pathlib import Path

import dense_three_preference_cases as fresh
from binding_portable import checksum
from dense_action_parent import isolated

fit = fresh.fit
prior = fit.replay.prior
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
KNOWN, NEW, TOOLS = PANELS = (prior.NEW, "unseen", prior.TOOLS)
control = prior.previous.control


@cache
def stage(panel):
    if panel not in PANELS:
        raise ValueError("Unknown value trial")
    z = isolated(prior.previous)
    z.ROOT, z.ORDER, z.PANELS, z.fit = ROOT, fit.ORDER, (panel,), fit
    if panel != TOOLS:
        z.FRESH = panel
        z.fresh = (fresh if panel == NEW else prior.fresh).panel()
    spec = z.spec
    z.spec = lambda arm: {**spec(arm), "driver_value": checksum(SCRIPT)}
    run = z.stage()
    if panel != TOOLS:
        run.CROSS, run.cases = panel, z.fresh
    check = run.checked

    @cache
    def checked(key, arm, file=None):
        if key != panel:
            raise ValueError("Unexpected evaluation")
        result = check(key, arm, file)
        if (
            panel == KNOWN
            and arm in (fit.BASE, fit.BOOST, fit.QUIET)
            and result[:2] != prior.stage(KNOWN).checked(KNOWN, arm)[:2]
        ):
            raise ValueError("Changed decision or signal from the original")
        return result

    run.checked = checked
    return run


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, control.runner.BUILD, control.gain.READY]
    if panel == NEW:
        deps.append(fresh.READY)
    if panel == KNOWN:
        deps.append(prior.marker(KNOWN, fit.RESET))
    if panel == TOOLS:
        deps.append(marker(NEW, fit.RESET))
    for arm in fit.ORDER:
        p = marker(panel, arm)
        yield Work(
            "name-value-" + panel + "-" + arm,
            p,
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            stage(panel).sessions().run(arm)
        else:
            stage(panel).run(panel, arm)
