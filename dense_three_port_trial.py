"""Test cross-cut transfers from the saved file with no source model present."""

import sys
from pathlib import Path

import dense_three_port_fit as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
trial = isolated(fit.selected.source)
trial.SCRIPT, trial.ROOT = SCRIPT, fit.ROOT.parent / "trials"
trial.fit = fit
trial.ORDER = (trial.BASE, *fit.ORDER)


def calibration():
    for cut in fit.CUTS:
        yield fit.job(cut)


def jobs(p):
    from campaign import Work

    for job in trial.jobs(p):
        yield Work(
            job.key.replace("twin-", "port-", 1), job.marker, job.command, job.requires
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        trial.run(*sys.argv[1:])
