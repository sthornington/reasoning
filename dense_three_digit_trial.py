"""Replay the exact frozen selection controls on matched shifts in numerical values."""

import sys
from pathlib import Path

import dense_three_digit_shift as data
import dense_three_select_trial as previous
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit, runner = previous.fit, previous.runner
trial = isolated(previous.earlier.source)
trial.SCRIPT, trial.ROOT = SCRIPT, data.ROOT / "generation"
trial.previous, trial.fit, trial.data = previous.trial, fit, data
trial.ORDER, trial.runner = previous.trial.ORDER, runner


def jobs():
    from campaign import Work

    for j in trial.trials():
        _, c, _ = j.command[-3:]
        yield Work(
            j.key.replace("detour-", "digits-", 1),
            j.marker,
            j.command,
            (*j.requires, data.DEST, fit.marker(c), runner.native(runner.TOOLS).BUILD),
        )


def verify(p, c):
    trial.verify(p, c)
    return previous.check_signals(trial.stage(p, c), p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, c, a = sys.argv[1:]
        fit.checked(c)
        trial.run(p, c, a)
        if a == trial.RESET:
            print("Verified frozen selector", verify(p, c), flush=True)
