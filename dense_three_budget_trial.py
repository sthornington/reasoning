"""Test the independently running student on the sealed controls and search tasks."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_budget_fit as fit
import dense_three_cutoff_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
STOCK, TOOLS = PANELS = (previous.STOCK, previous.TOOLS)


@cache
def experiment():
    z = isolated(previous)
    z.SCRIPT, z.ROOT, z.fit = SCRIPT, ROOT, fit
    return z


@cache
def stage(panel):
    if panel not in PANELS:
        raise ValueError("Unknown reasoning retention test")
    s = experiment().stage(panel)
    if panel == STOCK:
        cfg, base = s.config, s.checked
        s.config = lambda p, arm: {
            **cfg(p, arm),
            "driver_budget": checksum(previous.SCRIPT),
        }

        @cache
        def checked(p, arm, file=None):
            result = base(p, arm, file)
            if (
                arm in previous.fit.ORDER
                and result[:2] != previous.stage(p).checked(p, arm)[:2]
            ):
                raise ValueError("Common response or layer 13 signal changed")
            return result

        s.checked = checked
    else:
        spec = s.spec
        s.spec = lambda arm: {**spec(arm), "driver_budget": checksum(previous.SCRIPT)}
    return s


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    if panel not in PANELS:
        raise ValueError("Unknown budget panel")
    for task in experiment().jobs(panel):
        prereqs = tuple(
            marker(STOCK, fit.RESET)
            if p == experiment().marker(previous.KNOWN, fit.RESET)
            else p
            for p in task.requires
        )
        yield replace(
            task,
            key="reasoning-budget-" + panel + "-" + task.command[-1],
            requires=(*prereqs, previous.marker(STOCK, fit.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            stage(panel).sessions().run(arm)
        else:
            stage(panel).run(panel, arm)
