"""Keep the direction fixed and regenerate with each observation reader."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_mobile_trial as previous
import dense_three_observation_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ORDER = fit.ORDER
ROOT = fit.ROOT / "native"
READY = ROOT / "held.json"
trial = isolated(previous.prior)
trial.SCRIPT, trial.ROOT, trial.READY = SCRIPT, ROOT, READY
trial.cap, trial.fit, trial.ORDER = fit.cap, fit, ORDER
trial.native = previous.trial.native
original = trial.held
original_config = trial.config


def config():
    return {
        **original_config(),
        "loader": checksum(previous.prior.SCRIPT),
        "native_program": checksum(previous.runner.SCRIPT),
        "control": read(previous.READY)["digest"],
    }


@cache
def held(file=None):
    replies = original(file)
    if replies[fit.BASE][0] != previous.held()[fit.BASE][0]:
        raise ValueError("Unchanged baseline no longer matches")
    return replies


trial.config, trial.held = config, held


def job():
    j = trial.held_job()
    return replace(
        j, key="observation-weight-trial", requires=(*j.requires, previous.READY)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] != ["held"]:
            raise ValueError("Expected supplied histories")
        trial.run()
