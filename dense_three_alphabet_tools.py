"""Check for damage to searches, complete sessions and matched reading controls."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_alphabet_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
runner, fit, physical = trial.runner, trial.fit, trial.physical
ORDER = (fit.BASE, fit.ROUTE, fit.BOTH, fit.RESET)
ROOT = fit.ROOT / "sessions"


@cache
def stage(c):
    if c not in fit.cap.CUTS:
        raise ValueError("Unknown physical file")
    z = isolated(trial.parent.tools)
    z.ROOT, z.ORDER = ROOT / c, ORDER
    z.cut = SimpleNamespace(
        FULL=fit.BASE,
        CUT=fit.BASE,
        RESET=fit.RESET,
        SHORT=ORDER,
        head=lambda a: fit.head(c, a),
        deployment=lambda a: physical.engine().deployment(c),
    )
    native = runner.native(runner.TOOLS)
    z.binary = lambda a: native.EXE

    def config(a):
        if a not in ORDER:
            raise ValueError("Unregistered tool trial")
        original = trial.parent.evidence().config(trial.parent.fit.BASE)
        return {
            "driver": checksum(SCRIPT),
            "native": native.built(),
            "cut": c,
            "arm": a,
            "deployment": read(physical.export.READY)["digest"],
            "loader": checksum(physical.stream.SCRIPT),
            "alphabet": read(fit.marker(c))["digest"],
            "head": checksum(fit.head(c, a)),
            "model": physical.engine().deployment(c)[1],
            "exe": checksum(native.EXE),
            **{key: original[key] for key in ("benchmark", "audit", "session")},
        }

    z.config = config
    return z.stage(True)


def marker(c):
    return stage(c).marker(fit.RESET)


def jobs(c):
    from campaign import Work

    deps = [
        fit.marker(c),
        trial.marker(c, trial.REPLAY),
        runner.native(runner.TOOLS).BUILD,
        stage(c).s.VERIFY,
    ]
    for a in ORDER:
        path = stage(c).marker(a)
        yield Work(
            "alphabet-tools-" + c + "-" + a,
            path,
            (*fit.cap.twin.job(fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)


def run(c, a):
    fit.checked(c)
    (ROOT / c).mkdir(exist_ok=True, parents=True)
    z = stage(c)
    with physical.engine().active(c):
        z.run(a)
    z.checked(a)
    if a == fit.RESET:
        for k in ORDER:
            z.checked(k)
        print("Verified search, reading and rollback", c, flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
