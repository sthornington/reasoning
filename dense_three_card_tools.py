"""Recheck autonomous lookup and reading after a same-budget block substitution."""

import sys
from functools import cache
from pathlib import Path

import dense_three_card_trial as trial
import dense_three_format_tools as earlier
from binding_portable import checksum
from width_study import read

edit, p = trial.edit, trial.p
ROOT = edit.ROOT / "tools"
SCRIPT = Path(__file__)


def config(arm):
    _, ref, _, v = edit.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "file": ref,
        "arm": arm,
        "benchmark": earlier.config(edit.word.PLUS),
        "prior": read(earlier.stage().marker(edit.word.RESET))["digest"],
        "commands": read(trial.marker(edit.RESET))["digest"],
        "vector": trial.b.checked_files()["vectors"][v],
    }


@cache
def stage():
    isolate = p.tr.trial.isolate
    template = earlier.route.control.depth
    run = isolate(template)
    run.trial = isolate(template.trial)
    run.trial.ORIGINAL, run.trial.RESET = edit.BASE, edit.RESET
    run.trial.deployment = edit.deployment
    run.ORDER = edit.ORDER
    run.config = config
    session = run.stage()
    session.ROOT = ROOT
    verify = session.checked

    def checked(name, file=None):
        result = verify(name, file)
        if name == edit.BASE:
            ref = earlier.stage().checked(edit.word.PLUS)
            if result[:2] != ref[:2] or result[4] != ref[4]:
                raise ValueError("Changed evidence baseline")
        return result

    session.checked = checked
    return session


def jobs():
    from campaign import Work

    deps = [trial.marker(edit.RESET), earlier.stage().marker(edit.word.RESET)]
    for arm in edit.ORDER:
        path = stage().marker(arm)
        yield Work(
            "card-autonomous-" + arm,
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
