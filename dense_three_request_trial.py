"""Free generation on unseen requests and unchanged multi-step and reasoning panels."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_trial as previous
import dense_three_request_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT
data = fit.trace.data
FRESH = "requests"
DIRECT, TOOLS, WIND, TRANSFER = previous.PANELS
PANELS = (FRESH, DIRECT, TOOLS, TRANSFER)
t = fit.t


@cache
def engine():
    z = isolated(previous)
    z.fit, z.SCRIPT, z.ROOT = fit, SCRIPT, ROOT
    s = z.stage()
    config = s.config
    s.config = lambda arm, panel=DIRECT: {
        **config(arm, panel),
        "wrapper": checksum(previous.SCRIPT),
    }
    return z


@cache
def fresh():
    # Use the standard unmodified decoder. No intervention flags, target, or reply prefix.
    s = isolated(previous.previous)
    s.SCRIPT, s.fit, s.WIND = SCRIPT, fit, FRESH
    s.ORDERS = {FRESH: fit.ORDER, DIRECT: fit.ORDER}
    config = s.config
    s.config = lambda arm, panel=FRESH: {
        **config(arm, panel),
        "panel_digest": read(data.READY)["digest"],
        "decoder_driver": checksum(previous.previous.SCRIPT),
    }

    @cache
    def inputs(panel):
        if panel != FRESH:
            raise ValueError("Unknown request panel")
        return [seq for seq, _, _ in data.checked()["test"]]

    s.inputs = inputs
    return s


def stage():
    return engine().stage()


def sessions():
    return engine().sessions()


def marker(panel, arm):
    if panel == FRESH:
        return fresh().marker(arm, panel)
    return engine().marker(panel, arm)


def jobs(panel):
    from campaign import Work

    if panel not in PANELS:
        raise ValueError("Unknown evaluation")
    if panel != FRESH:
        for job in engine().jobs(panel):
            yield replace(job, key="compact-request-" + panel + "-" + job.command[-1])
        return
    deps = [fit.READY, data.READY, previous.previous.x.BUILD, marker(DIRECT, fit.BASE)]
    for arm in fit.ORDER:
        p = marker(panel, arm)
        yield Work(
            "compact-request-unseen-" + arm,
            p,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(p)


def run(panel, arm):
    if panel == FRESH:
        return fresh().run(arm, panel)
    if panel == TOOLS:
        (ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
        return sessions().run(arm)
    if panel in (DIRECT, TRANSFER):
        return stage().run(arm, panel)
    raise ValueError("Unknown request evaluation")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
