"""Generate fresh answers and apply the same subject, reasoning and tool controls."""

import sys
from pathlib import Path

import dense_three_detour_trial as source
import dense_three_mix_exam as exam
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit = exam.fit
trial = isolated(exam.selected.source)
trial.SCRIPT, trial.ROOT = SCRIPT, exam.ROOT / "transfer"
trial.fit = fit
trial.ORDER = (trial.BASE, *fit.ORDER)
fresh = isolated(source)
fresh.SCRIPT, fresh.ROOT = SCRIPT, exam.ROOT / "runs"
fresh.previous, fresh.fit, fresh.data = trial, fit, exam
fresh.ORDER = trial.ORDER


def jobs():
    from campaign import Work

    for j in fresh.trials():
        _, cut, _ = j.command[-3:]
        yield Work(
            j.key.replace("detour-", "mix-exam-", 1),
            j.marker,
            j.command,
            (*j.requires, fit.marker(cut), exam.DEST),
        )


def transfer(p):
    from campaign import Work

    if p not in (trial.REPLAY, trial.TOOLS):
        raise ValueError("Unknown transfer")
    for j in trial.jobs(p):
        _, cut, _ = j.command[-3:]
        old = trial.marker(trial.WORDS[1], cut, trial.RESET)
        deps = tuple(
            fresh.marker(exam.NEW, cut, trial.RESET) if path == old else path
            for path in j.requires
        )
        yield Work(j.key.replace("twin-", "mix-exam-", 1), j.marker, j.command, deps)


def run(p, cut, a):
    fit.checked(cut)
    if p in exam.PANELS:
        fresh.run(p, cut, a)
    elif p in (trial.REPLAY, trial.TOOLS):
        trial.run(p, cut, a)
    else:
        raise ValueError("Invalid phase")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
