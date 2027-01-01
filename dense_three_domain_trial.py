"""Verify complete autonomous replies on the held factorial histories."""

from functools import cache
from pathlib import Path

import dense_three_domain_fit as fit
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
data = fit.data
PANEL = "missing-records"
trial = isolated(fit.sessions.logic)
trial.SCRIPT, trial.ROOT, trial.fit, trial.PANELS = (
    SCRIPT,
    fit.ROOT / "replies",
    fit.model,
    (PANEL,),
)


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unknown domain test")
    rows = fit.capture.inputs()[data.TRAIN :]
    if len(rows) != data.HELD or any(x[:2] != [0, 0] for x in rows):
        raise ValueError("Wrong test histories")
    return rows


trial.inputs = inputs


@cache
def stage(c):
    z = trial.stage(c, PANEL)
    original = z.config
    z.config = lambda p, a: {**original(p, a), "panel_id": read(data.READY)["digest"]}
    return z


def marker(c):
    return stage(c).marker(PANEL, fit.RESET)


def verify(c):
    fit.checked(c)
    z = stage(c)
    raw, signals, *_ = z.checked(PANEL, fit.BASE)
    if (raw, signals) != z.checked(PANEL, fit.RESET)[:2] or any(
        z.checked(PANEL, a)[1] != signals for a in fit.EDITS
    ):
        raise ValueError("Changed comparison or incomplete restoration")


def run(c, a):
    z = stage(c)
    before = fit.checked(c)
    with trial.physical.engine().active(c):
        prepare_student([SCRIPT.name])
        z.run(PANEL, a)
        raw, signals, seconds, rss = z.checked(PANEL, a)
    if signals != z.checked(PANEL, fit.BASE)[1] or before != fit.checked(c):
        raise ValueError("Changed generation context")
    if a == fit.RESET:
        verify(c)
    print(
        "Verified complete replies",
        c,
        a,
        len(raw),
        round(seconds, 2),
        round(rss, 1),
        flush=True,
    )


def jobs(c):
    from campaign import Work

    driver = fit.f.cap.twin.job(fit.f.cap.twin.CUTS[0]).command[:-2]
    deps = [fit.marker(c), data.READY, trial.runner.native(trial.runner.LOGIC).BUILD]
    for a in fit.ORDER:
        path = stage(c).marker(PANEL, a)
        yield Work(
            "domain-reply-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
