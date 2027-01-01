"""Repeat autonomous searches and supplied readings on the word correction."""

import sys
from functools import cache
from pathlib import Path

import dense_three_format_trial as trial
import dense_three_route_tools as route
from binding_portable import checksum
from width_study import read

edit = trial.edit
SCRIPT = Path(__file__)
ROOT = edit.ROOT / "tools"


def config(arm):
    _, ref, _, vector = edit.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "runner": checksum(route.SCRIPT),
        "arm": arm,
        "model": ref,
        "vector": trial.b.checked_files()["vectors"][vector],
        "fit": read(edit.READY)["digest"],
        "benchmark": route.control.config(edit.KEY, edit.f.TWICE),
        "reference": read(route.control.stage(edit.KEY).marker(edit.f.RESET))["digest"],
        "restore": read(trial.marker(trial.SHORT, edit.RESET))["digest"],
    }


@cache
def stage():
    return route.make_session(edit.KEY, ROOT, edit.ORDER, edit.deployment, config)


def jobs():
    from campaign import Work

    deps = [
        trial.marker(trial.SHORT, edit.RESET),
        route.control.stage(edit.KEY).marker(edit.f.RESET),
    ]
    for arm in edit.ORDER:
        path = stage().marker(arm)
        yield Work(
            "format-tools-" + arm,
            path,
            (*trial.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(exist_ok=True, parents=True)
        stage().run(sys.argv[1])
