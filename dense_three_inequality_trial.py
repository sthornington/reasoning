"""Generate replies on value crossings with different inequality language."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_inequality_panel as data
import dense_three_local_rule_trial as parent
from dense_action_parent import isolated

SCRIPT = Path(__file__)
PANEL = "inequality-language"
fit = parent.fit
replica = isolated(parent)
trial = replica.trial
trial.SCRIPT = trial.trial.SCRIPT = SCRIPT
trial.trial.ROOT = fit.ROOT / "wording"
trial.PANEL = replica.study.PANEL = PANEL
trial.trial.PANELS = (PANEL,)
trial.data = data


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unknown transfer panel")
    return [[0, 0, *v] for v in data.checked()["prompts"]]


trial.inputs = trial.trial.inputs = inputs


def verify(c):
    fit.checked(c)
    z = trial.stage(c)
    answers = {}
    for k in fit.ORDER:
        raw, signal, *_ = z.checked(PANEL, k)
        if len(raw) != data.N or signal != z.checked(PANEL, fit.BASE)[1]:
            raise ValueError("Changed comparison or count")
        answers[k] = raw
    replica.study.validate(answers)
    return answers


trial.verify = replica.study.verify = verify


def jobs(c):
    for job in replica.study.jobs(c):
        if "-reply-" in job.key:
            yield replace(
                job,
                key=job.key.replace("evidence-reader-", "decision-rule-transfer-"),
                command=(*job.command[:-4], SCRIPT.name, *job.command[-3:]),
                requires=(
                    *job.requires,
                    data.READY,
                    data.REF,
                    fit.native(fit.LOGIC).BUILD,
                ),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, kind, a = sys.argv[1:]
        if kind != "reply":
            raise ValueError("Unknown wording experiment")
        trial.run(c, a)
