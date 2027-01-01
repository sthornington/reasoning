"""Autonomous tool decisions after separating continuation and action edits."""

import sys
from functools import cache
from pathlib import Path

import dense_three_finish_tools as control
import dense_three_route_trial as trial
from binding_portable import checksum
from width_study import read

edit, f, tr, j = trial.edit, trial.f, trial.tr, trial.j
SCRIPT = Path(__file__)
ORDER = (edit.BASE, edit.CONTINUE, edit.CHOOSE, edit.BOTH, edit.SWAP, edit.RESET)


def config(key, arm):
    if arm not in ORDER:
        raise ValueError("No comparison")
    _, ref, _, v = edit.deployment(key, arm)
    return {
        "driver": checksum(SCRIPT),
        "depth": key,
        "arm": arm,
        "ref": ref,
        "vector": tr.b.checked_files()["vectors"][v],
        "fit": read(edit.marker(key))["digest"],
        "trial": read(trial.marker(key, edit.RESET))["digest"],
        "benchmark": control.config(key, f.TWICE),
        "replicate": read(control.stage(key).marker(f.RESET))["digest"],
    }


@cache
def stage(key):
    return make_session(
        key,
        edit.ROOT / ("tools-" + key),
        ORDER,
        lambda arm: edit.deployment(key, arm),
        lambda arm: config(key, arm),
    )


def make_session(key, root, order, deployment, configuration):
    if key not in f.CUTS:
        raise ValueError("Unknown depth")
    run = tr.trial.isolate(control.depth)
    run.trial = tr.trial.isolate(control.depth.trial)
    run.trial.ORIGINAL, run.trial.RESET = order[0], order[-1]
    run.trial.deployment = deployment
    run.ORDER = order
    run.config = configuration
    session = run.stage()
    session.ROOT = root
    check = session.checked

    def checked(name, file=None):
        result = check(name, file)
        if name == order[0]:
            earlier = control.stage(key).checked(f.TWICE)
            if result[:2] != earlier[:2] or result[4] != earlier[4]:
                raise ValueError("The reference tool histories changed")
        return result

    session.checked = checked
    return session


def jobs():
    from campaign import Work

    for key in f.CUTS:
        deps = [control.stage(key).marker(f.RESET), trial.marker(key, edit.RESET)]
        for arm in ORDER:
            path = stage(key).marker(arm)
            yield Work(
                "route-tools-" + key + "-" + arm,
                path,
                (*j.c.d.job().command[:-2], SCRIPT.name, key, arm),
                tuple(deps),
            )
            deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        session = stage(sys.argv[1])
        session.ROOT.mkdir(parents=True, exist_ok=True)
        session.run(sys.argv[2])
