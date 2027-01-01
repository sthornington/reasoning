"""Repeat just the reordered half and pair each response with its previous run."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_numeric_trial as parent
import dense_three_subject_generate as panels
from dense_action_parent import isolated

SCRIPT = Path(__file__)
data = panels.data
PANEL = "numeric-fields"
fit = parent.fit
replica = isolated(parent)
trial = replica.trial
trial.SCRIPT = trial.trial.SCRIPT = SCRIPT
trial.trial.ROOT = fit.ROOT / "moved"
trial.PANEL = replica.study.PANEL = PANEL
trial.trial.PANELS = (PANEL,)
trial.data = data


def inputs(p):
    if p != PANEL:
        raise ValueError("Unknown field panel")
    return data.inputs()


trial.inputs = trial.trial.inputs = inputs


def verify(c):
    fit.checked(c)
    z = trial.stage(c)
    original = parent.trial.stage(c)
    answers = {}
    for k in fit.ORDER:
        raw, signal, *_ = z.checked(PANEL, k)
        if len(raw) != data.N or signal != z.checked(PANEL, fit.BASE)[1]:
            raise ValueError("Changed comparison or count")
        earlier = original.checked(parent.PANEL, k)[0]
        if len(earlier) != data.N:
            raise ValueError("Missing original histories")
        answers[k] = earlier + raw
    parent.validate(answers)
    return answers


trial.verify = replica.study.verify = verify


def jobs(c):
    for job in replica.study.jobs(c):
        if "-reply-" in job.key:
            yield replace(
                job,
                key=job.key.replace("evidence-reader-", "decision-span-moved-"),
                command=(*job.command[:-4], SCRIPT.name, *job.command[-3:]),
                requires=(
                    *job.requires,
                    parent.trial.marker(c),
                    data.READY,
                    panels.REF,
                    fit.native(fit.LOGIC).BUILD,
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, kind, a = sys.argv[1:]
        if kind != "reply":
            raise ValueError("Unknown replay")
        trial.run(c, a)
