"""Verify rule and code changes with no access to matched prompts during inference."""

import sys
from functools import cache
from pathlib import Path

import dense_three_donor_trial as previous
import dense_three_word_testbed as fresh
from binding_portable import checksum
from dense_action_parent import isolated

fit = fresh.fit
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
NEW, FRESH, TOOLS = PANELS = ("unseen", previous.FRESH, previous.TOOLS)


@cache
def stage(panel):
    if panel not in PANELS:
        raise ValueError("Unexpected comparison")
    z = isolated(previous)
    z.ROOT, z.ORDER, z.PANELS, z.fit = ROOT, fit.ORDER, (panel,), fit
    if panel == NEW:
        z.FRESH, z.fresh = NEW, fresh.panel()
    spec = z.spec
    z.spec = lambda arm: {**spec(arm), "rule_code": checksum(SCRIPT)}
    run = z.stage()
    check = run.checked

    @cache
    def checked(key, arm, file=None):
        if key != panel:
            raise ValueError("Changed evaluation inputs")
        out = check(key, arm, file)
        if (
            key == FRESH
            and arm in (fit.BASE, fit.DONOR)
            and out[:2] != previous.stage().checked(key, arm)[:2]
        ):
            raise ValueError("Transfer baseline changed")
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
        fresh.READY if panel == NEW else previous.stage().marker(panel, fit.RESET),
    ]
    for arm in fit.ORDER:
        p = marker(panel, arm)
        yield Work(
            "premise-rule-" + panel + "-" + arm,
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
