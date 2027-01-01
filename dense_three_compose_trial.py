"""Test independent and joined edits with no oracle information or extra steps."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_action_trial as original
import dense_three_axis_trial as axis
import dense_three_compose_fit as fit
import dense_three_factorial_trial as fresh
import dense_three_key_trial as key
import dense_three_request_trial as request
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
TOOLS, FRESH, DIRECT, TRANSFER = PANELS = (
    request.TOOLS,
    fresh.PANEL,
    request.DIRECT,
    request.TRANSFER,
)
t = fit.t


@cache
def engine():
    z = isolated(original)
    z.fit, z.SCRIPT, z.ROOT = fit, SCRIPT, fit.ROOT
    s = z.stage()
    config = s.config
    s.config = lambda arm, panel=DIRECT: {
        **config(arm, panel),
        "wrapper": checksum(original.SCRIPT),
    }
    s.sessions = sessions
    return z


def stage():
    return engine().stage()


@cache
def independent():
    z = isolated(fresh)
    z.SCRIPT, z.fit, z.ORDER = SCRIPT, fit, fit.ORDER
    s = z.stage()
    cfg = s.config
    s.config = lambda arm, panel=FRESH: {
        **cfg(arm, panel),
        "factorial": checksum(fresh.SCRIPT),
    }
    return s


@cache
def sessions():
    z = isolated(key)
    z.fit, z.ROOT, z.SCRIPT, z.EXEC = (
        fit,
        fit.ROOT,
        SCRIPT,
        (fit.BASE, *fit.EDITS, fit.RESET),
    )
    cfg = z.spec
    z.spec = lambda arm: {**cfg(arm), "decoder": checksum(key.SCRIPT)}
    return z.sessions()


def existing(arm):
    if arm == fit.IDENTIFIER:
        return axis.trials().stage().sessions()
    if arm == fit.REQUEST:
        return request.sessions()
    return sessions()


def marker(panel, arm):
    if panel == TOOLS:
        return existing(arm).marker(arm)
    if panel == FRESH:
        return independent().marker(arm, panel)
    return engine().marker(panel, arm)


def jobs(panel):
    from campaign import Work

    if panel in (DIRECT, TRANSFER):
        for j in engine().jobs(panel):
            yield replace(j, key="compose-" + panel + "-" + j.command[-1])
        return
    if panel not in (TOOLS, FRESH):
        raise ValueError("Unknown composite study")
    deps = [fit.READY]
    if panel == TOOLS:
        deps.extend(
            [
                request.marker(TOOLS, fit.RESET),
                existing(fit.IDENTIFIER).marker(fit.RESET),
            ]
        )
        arms = (fit.BASE, *fit.EDITS, fit.RESET)
    else:
        deps.extend([fresh.data.READY, fresh.marker(fit.RESET), fresh.previous.x.BUILD])
        arms = fit.ORDER
    for arm in arms:
        dest = marker(panel, arm)
        yield Work(
            "compose-" + panel + "-" + arm,
            dest,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (fit.ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            sessions().run(arm)
        elif panel == FRESH:
            independent().run(arm, panel)
        elif panel in (DIRECT, TRANSFER):
            stage().run(arm, panel)
        else:
            raise ValueError("Unknown composite evaluation")
