"""Evaluate the same serialized head on autonomous evidence searches and readings."""

import sys
from functools import cache
from pathlib import Path

import dense_three_address_trial as trial
import dense_three_format_tools as earlier
from binding_portable import checksum
from width_study import read

f, word = trial.f, trial.word
ROOT = f.ROOT / "tools"
SCRIPT = Path(__file__)


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "decoder": trial.config(arm),
        "benchmark": earlier.config(word.PLUS),
        "reference": read(earlier.stage().marker(word.RESET))["digest"],
        "restore": read(trial.marker(f.RESET))["digest"],
    }


def deployment(arm):
    if arm not in f.ORDER:
        raise ValueError("Unexpected copy head")
    return (*word.deployment(word.PLUS)[:3], arm)


@cache
def stage():
    isolate = f.p.tr.trial.isolate
    run = isolate(trial.prior.evidence)
    run.trial = isolate(trial.t)
    run.trial.ORIGINAL, run.trial.RESET = f.BASE, f.RESET
    run.trial.deployment = deployment
    run.b = isolate(trial.b)
    run.b.vector = f.path
    run.binary = lambda n: trial.binary(trial.TOOLS)
    run.ORDER = f.ORDER
    run.config = config
    session = run.stage()
    session.ROOT = ROOT
    verify = session.checked

    def checked(name, file=None):
        result = verify(name, file)
        if name == f.BASE:
            ref = earlier.stage().checked(word.PLUS)
            if result[:2] != ref[:2] or result[4] != ref[4]:
                raise ValueError("Changed autonomous reference")
        return result

    session.checked = checked
    return session


def jobs():
    from campaign import Work

    deps = [trial.marker(f.RESET), earlier.stage().marker(word.RESET)]
    for arm in f.ORDER:
        path = stage().marker(arm)
        yield Work(
            "address-evidence-" + arm,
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
