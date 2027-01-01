"""Reload each transfer at constant size and collect independent replies and tool use."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary_trial as control
import dense_three_donor_testbed as fresh
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

fit = fresh.fit
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
SELF = "self"
FRESH = "fresh"
CROSS, TOOLS = control.CROSS, control.TOOLS
ORDER = (fit.BASE, SELF, *fit.EDITS, fit.RESET)
PANELS = (FRESH, CROSS, TOOLS)


def deployment(arm):
    return (
        fit.parent.deployment(fit.parent.EDIT) if arm == SELF else fit.deployment(arm)
    )


def head(arm):
    if arm not in ORDER:
        raise ValueError("Unrecognized donor comparison")
    return control.gain.HEAD if arm == SELF else control.prior.HEAD


def spec(arm):
    origin = control.prior.spec(fit.BASE)
    if arm == SELF:
        expected = control.gain.checked()["sha"]
    else:
        expected = origin["head"]
    if checksum(head(arm)) != expected:
        raise ValueError("Unexpected delivery vector")
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(control.SCRIPT),
        "origin": origin,
        "original": {"model": deployment(arm)[1]},
        "head": expected,
        "arm": arm,
        "fit": read(fit.READY)["digest"],
    }


@cache
def requests(panel):
    if panel == CROSS:
        return control.requests(panel)
    if panel == FRESH:
        return [[0, 0, *seq] for seq in fresh.checked()]
    raise ValueError("Expected a reasoning test")


def config(panel, arm):
    return {
        **spec(arm),
        "panel": panel,
        "native": control.runner.instrument().built(),
        "source_inputs": read(fresh.READY if panel == FRESH else control.cases.READY)[
            "digest"
        ],
        "requests": digest(requests(panel)),
    }


@cache
def stage():
    z = isolated(control)
    z.ROOT = ROOT
    z.ARMS = {k: ORDER for k in PANELS}
    z.gain = SimpleNamespace(**vars(control.gain))
    z.gain.head = head
    z.gain.adapter = lambda arm: arm
    z.fit = SimpleNamespace(deployment=deployment, RESET=fit.RESET)
    z.spec, z.config, z.requests = spec, config, requests
    original = z.checked

    @cache
    def checked(panel, arm, file=None):
        result = original(panel, arm, file)
        if panel == CROSS and arm in (fit.BASE, SELF):
            reference = control.gain.RESCALE if arm == SELF else fit.BASE
            if result[:2] != control.checked(panel, reference)[:2]:
                raise ValueError("Changed previously deployed answers or signals")
        return result

    z.checked = checked
    return z


def jobs(panel):
    from campaign import Work

    if panel not in PANELS:
        raise ValueError("No such transfer test")
    deps = [fit.READY, control.runner.BUILD, control.gain.READY]
    deps.append(fresh.READY if panel == FRESH else control.marker(panel, fit.RESET))
    for arm in ORDER:
        p = stage().marker(panel, arm)
        yield Work(
            "premise-donor-" + panel + "-" + arm,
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
            stage().sessions().run(arm)
        else:
            stage().run(panel, arm)
