"""Run independently chosen searches against the sealed teacher evidence collection."""

import sys
from functools import cache
from pathlib import Path

import dense_three_compare_trial as trial
from binding_portable import checksum
from width_study import read

e, base = trial.e, trial.base
ROOT = e.ROOT / "sessions"
SCRIPT = Path(__file__)
old = base.prior.evidence.original


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "decoder": trial.config(arm),
        "benchmark": old.config(base.b.MAIN),
        "restore": read(trial.marker(e.RESET))["digest"],
    }


def deployment(arm):
    if arm not in e.ORDER:
        raise ValueError("Unexpected action head")
    return (*base.word.deployment(base.word.PLUS)[:3], arm)


@cache
def stage():
    isolate = base.f.p.tr.trial.isolate
    run = isolate(base.prior.evidence)
    run.trial = isolate(base.t)
    run.trial.ORIGINAL, run.trial.RESET = e.BASE, e.RESET
    run.trial.deployment = deployment
    run.b = isolate(base.b)
    run.b.vector = e.path
    run.binary = lambda n: trial.binary(trial.TOOLS)
    run.ORDER = e.ORDER
    run.config = config
    session = run.stage()
    session.ROOT = ROOT
    return session


def jobs():
    from campaign import Work

    deps = [trial.marker(e.RESET), old.s.VERIFY, old.marker(base.b.RESET)]
    for arm in e.ORDER:
        path = stage().marker(arm)
        yield Work(
            "compare-search-" + arm,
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
