"""Run the action edits as independent files. No source or history supplied at test."""

import sys
from functools import cache
from pathlib import Path

import dense_three_action_fit as fit
import dense_three_topic_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT
DIRECT, TOOLS, WIND, TRANSFER = PANELS = (
    previous.DIRECT,
    "sessions",
    previous.WIND,
    previous.TRANSFER,
)
t = fit.t


@cache
def stage():
    z = isolated(previous)
    z.fit, z.SCRIPT, z.COMPARE = fit, SCRIPT, fit.ORDER
    z.ORDERS = {k: fit.ORDER for k in (DIRECT, TRANSFER, WIND)}
    z.sessions = sessions
    original = z.config
    z.config = lambda arm, panel=DIRECT: {
        **original(arm, panel),
        "trial": checksum(previous.SCRIPT),
    }
    return z


@cache
def sessions():
    z = isolated(previous.original_tools)
    z.ROOT, z.SCRIPT = ROOT / TOOLS, SCRIPT
    z.ORDER, z.fit, z.trial = fit.ORDER, fit, stage()
    config = z.config
    z.config = lambda arm: {
        **config(arm),
        "source": checksum(previous.original_tools.SCRIPT),
    }
    runner = z.stage()
    check = runner.checked

    @cache
    def checked(arm, file=None):
        result = check(arm, file)
        if arm == fit.BASE:
            ref = fit.cross.prior.stage().checked(fit.BASE)
            if result[:2] != ref[:2] or result[4] != ref[4]:
                raise ValueError("Changed prior search trajectory")
        return result

    runner.checked = checked
    return runner


def marker(panel, arm):
    if panel == TOOLS:
        return sessions().marker(arm)
    return stage().marker(arm, panel)


def jobs(panel):
    from campaign import Work

    if panel not in PANELS:
        raise ValueError("Unknown action evaluation")
    deps = [fit.READY, previous.x.BUILD, previous.data.READY]
    if panel == TOOLS:
        deps.extend(
            [marker(DIRECT, fit.RESET), fit.cross.prior.stage().marker(fit.RESET)]
        )
    if panel in (DIRECT, TRANSFER):
        deps.append(previous.old.marker(fit.parent.RESET, panel))
    order = fit.ORDER[1:] if panel in (DIRECT, TRANSFER) else fit.ORDER
    for arm in order:
        p = marker(panel, arm)
        yield Work(
            "tool-action-" + panel + "-" + arm,
            p,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            sessions().run(arm)
        else:
            stage().run(arm, panel)
