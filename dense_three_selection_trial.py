"""Freeze the 120B transfer before comparing all arms on the same untouched panel."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_preference_trial as previous
import dense_three_selection_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
NEW, TOOLS = PANELS = previous.NEW, previous.TOOLS
fresh = previous.fresh


@cache
def engine():
    z = isolated(previous)
    z.ROOT, z.SCRIPT, z.fit, z.PANELS = ROOT, SCRIPT, fit, PANELS
    return z


@cache
def stage(panel):
    s = engine().stage(panel)
    spec = s.spec
    s.spec = lambda arm: {**spec(arm), "parent_trial": checksum(previous.SCRIPT)}
    # Supply the new fingerprint to the numerical driver's enclosed config as well.
    config = s.config
    s.config = lambda key, arm: {
        **config(key, arm),
        "parent_trial": checksum(previous.SCRIPT),
    }
    if panel == NEW:
        check = s.checked

        @cache
        def checked(k, a, file=None):
            result = check(k, a, file)
            if (
                a in previous.fit.ORDER
                and result[:2] != previous.stage(k).checked(k, a)[:2]
            ):
                raise ValueError(
                    "Reference outputs or states changed between transfers"
                )
            return result

        s.checked = checked
    return s


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    if panel not in PANELS:
        raise ValueError("Unknown transfer test")
    for j in engine().jobs(panel):
        yield replace(
            j,
            key="selection-transfer-" + panel + "-" + j.command[-1],
            requires=(*j.requires, previous.marker(NEW, fit.RESET)),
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
