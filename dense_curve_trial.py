"""Require the smaller products to emit entire answers without a reference pass."""

import sys
from functools import cache
from pathlib import Path

import dense_boundary_trial as runner
import dense_curve_pack as pack
import dense_selector_trial as panel
from binding_portable import checksum
from width_study import read

RESET = "restore"
ORDER = (*pack.ARMS, RESET)
PARENT = pack.LARGE + "-" + panel.JOINT
TEACHER = panel.TEACHER


def marker(arm):
    if arm in (PARENT, TEACHER):
        return panel.stage().marker(arm)
    if arm not in ORDER:
        raise ValueError("Unregistered layout")
    return pack.ROOT / ("answers-" + arm + ".json")


def setup(arm):
    if arm not in ORDER:
        raise ValueError("Unknown variant")
    name = pack.STANDARD if arm == RESET else arm
    info, files = pack.verify(name)
    e = runner.e
    return {
        "study": checksum(Path(__file__)),
        "evaluator": checksum(Path(runner.__file__)),
        "launcher": checksum(Path(e.__file__)),
        "model": info["model"],
        "adapter": info["adapter"],
        "parameters": info["parameters"],
        "bytes": info["bytes"],
        "choices": read(pack.DONE)["digest"],
        "arm": arm,
        "owner": name,
        "cases": panel.cases.cfg(),
        "tokens": read(panel.cases.READY)["digest"],
        "parser": checksum(Path(runner.n.d.e.task.__file__)),
        "budgets": [24],
        "runtime": e.runtime(),
        "build": e.built(),
        "template": checksum(Path(e.mac_core.__file__)),
    }, files


@cache
def stage():
    work = pack.parts.fresh.clone(runner)
    work.cases = panel.cases
    work.ORDER = ORDER
    work.marker = marker
    work.setup = setup
    return work


def checked(arm):
    if arm in (PARENT, TEACHER):
        return panel.stage().experiment().checked(arm)
    return stage().checked(arm)


def jobs():
    from campaign import Work

    yield pack.job()
    for arm in ORDER:
        needs = [
            pack.DONE,
            panel.cases.READY,
            runner.e.BUILD,
            marker(PARENT),
            marker(TEACHER),
        ]
        if arm == RESET:
            needs.extend(marker(k) for k in pack.ARMS)
        yield Work(
            "curve-student-" + arm,
            marker(arm),
            (*panel.t.d.CMD[:-1], "dense_curve_trial.py", arm),
            tuple(needs),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(sys.argv[1])
