"""Test late-block compression with exactly the same layer 13 decision in both files."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_crossed as cases
import dense_three_mode_trial as source
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit, prior = cases.fit, source.prior
ROOT = cases.ROOT / "runs"
PANEL = cases.PANEL
LONG = "ridge19"
ORDER = (fit.BASE, LONG, *fit.EDITS, fit.RESET)


def deployment(arm):
    if arm != LONG:
        return fit.deployment(arm)
    cases.checked()
    n, ref, files, v = fit.source.deployment(fit.source.BASE)
    return (
        n,
        {**ref, "adapter": read(cases.READY)["data"]["sha"]},
        (files[0], cases.LONG),
        v,
    )


def native(arm):
    return prior.control.runner if arm == LONG else prior.runner


@cache
def requests(p):
    if p != PANEL:
        raise ValueError("Wrong test")
    return [[0, 0, *x] for x in cases.checked()]


@cache
def stage():
    z = isolated(prior.control)
    z.ROOT, z.ARMS, z.CROSS = ROOT, {PANEL: ORDER}, PANEL
    z.fit = source.replacement()
    z.fit.deployment = deployment
    z.fit.ORDER = ORDER
    z.gain = SimpleNamespace(**vars(prior.control.gain))
    z.gain.BASE = fit.BASE
    z.gain.adapter = lambda a: a
    z.gain.head = z.fit.head
    z.requests = requests
    z.runner = SimpleNamespace(EXE=None)
    old = z.buffers
    z.buffers = lambda p, a: (
        old(p, a)
        if a == LONG
        else prior.runner.memory(
            z.marker(p, a).with_suffix(".log").read_text(errors="replace")
        )
    )

    def cfg(p, a):
        return {
            "driver": checksum(SCRIPT),
            "test": read(cases.READY)["digest"],
            "panel": p,
            "arm": a,
            "original": {"model": deployment(a)[1]},
            "head": cases.cut.config()["gain"],
            "requests": digest(requests(p)),
            "native": native(a).instrument().built(),
            "control": checksum(prior.control.SCRIPT),
            "model_driver": checksum(source.SCRIPT),
            "source": checksum(cases.SCRIPT),
        }

    z.config = cfg
    oldcheck = z.checked

    @cache
    def verified(p, a, file=None):
        got = oldcheck(p, a, file)
        if a == fit.FULL and got[1] != oldcheck(p, LONG)[1]:
            raise ValueError("Changed comparison before the depth cut")
        return got

    z.checked = verified
    return z


def marker(arm):
    return stage().marker(PANEL, arm)


def jobs():
    from campaign import Work

    deps = [
        cases.READY,
        fit.READY,
        prior.runner.BUILD,
        prior.control.runner.BUILD,
        source.marker(source.PANEL, fit.RESET),
    ]
    for a in ORDER:
        dest = marker(a)
        yield Work(
            "crossed-test-" + a,
            dest,
            (*cases.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (a,) = sys.argv[1:]
        z = stage()
        z.runner.EXE = native(a).EXE
        z.run(PANEL, a)
