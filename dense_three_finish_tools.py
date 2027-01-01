"""Evaluate both answer-stopping strengths in independent evidence sessions."""

import sys
from functools import cache
from pathlib import Path

import dense_three_depth_tools as depth
import dense_three_finish_trial as trial
from binding_portable import checksum
from width_study import read

f, b, j = trial.f, trial.b, trial.j
SCRIPT = Path(__file__)
ORDER = f.ZERO, f.PLUS, f.TWICE, f.RESET


def deployment(key, arm):
    if key not in f.CUTS or arm not in ORDER:
        raise ValueError("Unknown tool comparison")
    return f.deployment(key, f.ZERO if arm == f.RESET else arm)


def config(key, arm):
    n, ref, _, vector = deployment(key, arm)
    return {
        "driver": checksum(SCRIPT),
        "depth": key,
        "arm": arm,
        "model": ref,
        "removed": n,
        "reference": depth.original.config(b.MAIN),
        "binary": depth.built(),
        "fit": read(f.READY)["digest"],
        "restore": read(trial.marker(key, f.RESET))["digest"],
        "depth_tools": read(depth.stage().marker(depth.trial.RESET))["digest"],
        "vector": b.checked_files()["vectors"][vector],
    }


@cache
def stage(key):
    if key not in f.CUTS:
        raise ValueError("Unknown depth")
    # Keep the compiled depth runners and all turn-by-turn validation. Isolate
    # the paths, weight selection and rollback reference for each comparison.
    run = trial.isolate(depth)
    run.trial = trial.isolate(depth.trial)
    run.trial.ORIGINAL, run.trial.RESET = f.ZERO, f.RESET
    run.trial.deployment = lambda arm: deployment(key, arm)
    run.ORDER = ORDER
    run.config = lambda arm: config(key, arm)
    session = run.stage()
    session.ROOT = f.ROOT / ("tools-" + key)
    return session


def jobs():
    from campaign import Work

    for key in f.CUTS:
        deps = [depth.stage().marker(depth.trial.RESET), trial.marker(key, f.RESET)]
        for arm in ORDER:
            path = stage(key).marker(arm)
            yield Work(
                "finish-tools-" + key + "-" + arm,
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
