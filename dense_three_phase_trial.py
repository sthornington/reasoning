"""Reload independent saved edits and test without any phase signals at decoding."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_phase_fit as fit
import dense_three_request_trial as prior
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
DIRECT, TOOLS, WIND, TRANSFER = PANELS = prior.previous.PANELS


@cache
def engine():
    if prior.previous.previous.JOINT in fit.ORDER:
        raise ValueError("Conflicting name for full-width reference")
    z = isolated(prior.previous)
    z.fit, z.SCRIPT, z.ROOT = fit, SCRIPT, fit.ROOT
    s = z.stage()
    config, marker, checked = s.config, s.marker, s.checked
    s.config = lambda arm, panel=DIRECT: {
        **config(arm, panel),
        "wrapper": checksum(prior.previous.SCRIPT),
    }

    def reuse(arm, panel=DIRECT):
        if arm == fit.DATE and panel == DIRECT:
            return prior.marker(panel, arm)
        return marker(arm, panel)

    @cache
    def inspect(arm, file=None, panel=DIRECT):
        if arm == fit.DATE and panel == DIRECT:
            return prior.stage().checked(arm, file, panel)
        return checked(arm, file, panel)

    s.marker, s.checked = reuse, inspect
    return z


def stage():
    return engine().stage()


def marker(panel, arm):
    return engine().marker(panel, arm)


def sessions():
    return engine().sessions()


def jobs(panel):
    for j in engine().jobs(panel):
        if panel == DIRECT and j.command[-1] == fit.DATE:
            continue
        yield replace(j, key="compact-phase-" + panel + "-" + j.command[-1])


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (fit.ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            sessions().run(arm)
        else:
            stage().run(arm, panel)
