"""Use the native per-depth decoder for identical interactive evidence sessions."""

import sys
from functools import cache
from pathlib import Path

import dense_three_fifth_trial as trial
import dense_three_route_tools as original
from binding_portable import checksum
from width_study import read

e, p = trial.edit, trial.p
ROOT = e.ROOT / "actions"
SCRIPT = Path(__file__)


def config(arm):
    _, ref, _, v = e.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "runner": trial.built(),
        "file": ref,
        "arm": arm,
        "vector": trial.b.checked_files()["vectors"][v],
        "baseline": original.config(e.KEY, e.parent.BOTH),
        "trial": read(trial.marker(trial.PANEL, e.RESET))["digest"],
        "before": read(original.stage(e.KEY).marker(e.parent.RESET))["digest"],
    }


@cache
def stage():
    isolate = p.tr.trial.isolate
    run = isolate(trial.evidence)
    run.trial = isolate(trial.t)
    run.trial.ORIGINAL, run.trial.RESET = e.BASE, e.RESET
    run.trial.deployment = e.deployment
    run.binary = lambda n: trial.binary(n, trial.TOOLS)
    run.ORDER = e.ORDER
    run.config = config
    session = run.stage()
    session.ROOT = ROOT
    verify = session.checked

    def checked(name, file=None):
        result = verify(name, file)
        if name == e.BASE:
            earlier = original.stage(e.KEY).checked(e.parent.BOTH)
            if result[:2] != earlier[:2] or result[4] != earlier[4]:
                raise ValueError("Different evidence trajectories on original")
        return result

    session.checked = checked
    return session


def jobs():
    from campaign import Work

    deps = [
        trial.marker(trial.PANEL, e.RESET),
        original.stage(e.KEY).marker(e.parent.RESET),
    ]
    for arm in e.ORDER:
        path = stage().marker(arm)
        yield Work(
            "fifth-actions-" + arm,
            path,
            (*trial.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        stage().run(sys.argv[1])
