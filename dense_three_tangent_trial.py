"""Generate from the selected comparison update and matched weight controls."""

import sys
from pathlib import Path

import dense_three_tangent_fit as study
import dense_three_twin_trial as source
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit = study.fit
trial = isolated(source)
trial.SCRIPT = SCRIPT
trial.ROOT = study.ROOT / "trials"
trial.fit = fit
trial.ORDER = (trial.BASE, *fit.ORDER)


def calibration():
    for cut in fit.CUTS:
        yield study.job(cut)


def jobs(p):
    from campaign import Work

    for work in trial.jobs(p):
        cut = work.command[-2]
        yield Work(
            work.key.replace("twin-", "tangent-", 1),
            work.marker,
            work.command,
            (*work.requires, study.marker(cut)),
        )


def checked(cut):
    study.checked(cut)
    return fit.checked(cut)


def run(p, cut, a):
    checked(cut)
    trial.run(p, cut, a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
