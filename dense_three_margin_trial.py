"""Fresh generation at the stronger penalty and exact repeated controls."""

import sys
from pathlib import Path

import dense_three_margin_control as controls
import dense_three_mix_trial as earlier
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit, exam = controls.fit, earlier.exam
replica = isolated(earlier)
replica.SCRIPT, replica.fit = SCRIPT, fit
trial, fresh = replica.trial, replica.fresh
trial.SCRIPT, trial.ROOT, trial.fit = SCRIPT, fit.ROOT / "transfer", fit
trial.ORDER = (trial.BASE, *fit.ORDER)
fresh.SCRIPT, fresh.ROOT, fresh.fit = SCRIPT, fit.ROOT / "new", fit
fresh.ORDER = trial.ORDER


def jobs():
    from campaign import Work

    for j in replica.jobs():
        p, c, _ = j.command[-3:]
        yield Work(
            j.key.replace("mix-exam-", "margin-fresh-", 1),
            j.marker,
            j.command,
            (*j.requires, earlier.fresh.marker(p, c, fit.RESET)),
        )


def transfer(p):
    from campaign import Work

    for j in replica.transfer(p):
        yield Work(
            j.key.replace("mix-exam-", "margin-fresh-", 1),
            j.marker,
            j.command,
            j.requires,
        )


def verify(p, c):
    fresh.verify(p, c)
    earlier.fresh.verify(p, c)
    current = fresh.stage(p, c)
    before = earlier.fresh.stage(p, c)
    for a in (trial.BASE, fit.BASE, fit.FULL, fit.RESET):
        if current.checked(p, a)[:2] != before.checked(p, a)[:2]:
            raise ValueError("Fresh comparison control changed")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, c, a = sys.argv[1:]
        replica.run(p, c, a)
        if a == fit.RESET and p in exam.PANELS:
            verify(p, c)
