"""Independent evidence sessions with a self-contained translated readout."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_space_audit as audit
import dense_three_translate_trial as trial
from binding_portable import checksum
from width_study import read

fit, x, t = trial.fit, trial.x, trial.t
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "sessions"
ORDER = trial.COMPARE


def config(arm):
    return {
        "driver": checksum(SCRIPT),
        "audit": checksum(audit.SCRIPT),
        "decoder": trial.config(arm),
        "benchmark": x.d.tools.old.config(t.base.b.MAIN),
        "restore": read(trial.marker(fit.RESET))["digest"],
    }


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unregistered evidence session")
    return (*trial.deployment()[:3], arm)


@cache
def stage():
    z = t.f.p.tr.trial.isolate(x.d.tools)
    z.e = SimpleNamespace(BASE=fit.BASE, RESET=fit.RESET, ORDER=ORDER, path=fit.path)
    z.trial, z.ROOT, z.config, z.deployment = x.stage(), ROOT, config, deployment
    session = z.stage()
    # Every verification reopens both panels. The restore check also reopens
    # the unedited control, so bind the prefix audit to the panel being read.
    original = SimpleNamespace(
        batches=session.batches, collect=session.collect, s=session.s
    )
    session.s = SimpleNamespace(**vars(original.s))
    verify = session.verify_panel

    def panel(name, label, bench, doc, cat):
        result = verify(name, label, bench, doc, cat)
        session.s.validate = lambda mode, traces, data: audit.checked_openings(
            original, name, mode, traces, data
        )
        return result

    session.verify_panel = panel
    return session


def jobs():
    from campaign import Work

    deps = [trial.marker(fit.RESET), x.d.tools.old.s.VERIFY, x.BUILD]
    for arm in ORDER:
        path = stage().marker(arm)
        yield Work(
            "translate-search-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        stage().run(sys.argv[1])
