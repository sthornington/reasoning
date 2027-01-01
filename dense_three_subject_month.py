"""Transfer the locked date selector to new subjects and month directions."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_month_trial as earlier
import dense_three_repeat_month as previous
import dense_three_subject_trial as deployed
from dense_action_parent import isolated

f = deployed.fit
SCRIPT = Path(__file__)
data = earlier.data
study = isolated(earlier)
study.ROOT = deployed.ROOT / "months"
study.SCRIPT, study.fit = SCRIPT, f
study.ORDER, study.BASE, study.RESET = f.ORDER, f.BASE, f.RESET
study.checked = study.model.checked = f.checked
study.model.head = f.head
study.model.marker = f.marker
study.model.ORDER, study.model.EDITS = f.ORDER, f.EDITS
study.model.BASE, study.model.RESET = f.BASE, f.RESET
study.trial.SCRIPT = study.trial.trial.SCRIPT = SCRIPT
study.trial.trial.ROOT = study.ROOT
study.trial.trial.runner = deployed.runner
marker = study.marker


def verify(c):
    f.checked(c)
    z = study.stage(c)
    base = z.checked(study.PANEL, f.BASE)
    parent = previous.study.stage(c).checked(previous.study.PANEL, f.BASE)
    if base[:2] != parent[:2] or any(
        z.checked(study.PANEL, a)[1] != base[1] for a in f.ORDER
    ):
        raise ValueError("Changed starting point or earlier decisions")
    raw = {a: z.checked(study.PANEL, a)[0] for a in f.ORDER}
    study.validate(raw)
    deployed.validate(raw)


study.trial.verify = verify


def jobs(c):
    for j in study.jobs(c):
        yield replace(
            j,
            key=j.key.replace("month-reply-", "subject-map-month-"),
            requires=(
                *j.requires,
                previous.marker(c),
                deployed.trial.marker(c),
                deployed.runner.native(deployed.runner.LOGIC).BUILD,
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        study.trial.run(*sys.argv[1:])
