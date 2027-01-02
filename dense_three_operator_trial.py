"""Compare pooled activation rows to the frozen two-projection reference."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_negation_trial as parent
import dense_three_operator_write as fit
from dense_action_parent import isolated

old = parent.study
runner = fit
ROOT = fit.ROOT
SCRIPT = Path(__file__)
PANEL = "polarity-pairs"
data = parent.data
study = isolated(old)
study.ROOT, study.SCRIPT, study.runner = ROOT, SCRIPT, runner
study.ORDER, study.EDITS, study.BASE, study.RESET = (
    fit.ORDER,
    fit.EDITS,
    fit.BASE,
    fit.RESET,
)
study.marker, study.checked, study.head = fit.marker, fit.checked, fit.head
model = study.model
model.head, model.marker, model.checked = fit.head, fit.marker, fit.checked
model.ORDER, model.EDITS, model.BASE, model.BOTH = (
    fit.ORDER,
    fit.EDITS,
    fit.BASE,
    fit.BOTH,
)
model.old.ROUTE = fit.BASE
trial, sessions = study.trial, study.sessions
trial.SCRIPT = trial.trial.SCRIPT = sessions.SCRIPT = sessions.engine.SCRIPT = (
    sessions.test.SCRIPT
) = SCRIPT
trial.trial.ROOT, sessions.engine.ROOT, sessions.test.ROOT = (
    ROOT / "replies",
    ROOT / "sessions",
    ROOT / "guards",
)
sessions.engine.ORDER = sessions.COMPARE = fit.ORDER
sessions.parent = old.sessions.engine
trial.trial.runner = sessions.engine.runner = sessions.test.runner = runner


study.PANEL = trial.PANEL = PANEL
trial.trial.PANELS = (PANEL,)
trial.data = data


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unknown polarity panel")
    return [[0, 0, *x] for x in data.checked()["prompts"]]


trial.inputs = trial.trial.inputs = inputs


def verify(c):
    fit.checked(c)
    z = trial.stage(c)
    first = z.checked(PANEL, fit.BASE)
    if first[:2] != old.trial.stage(c).checked(PANEL, fit.BASE)[:2]:
        raise ValueError("Pooled runner changed the earlier reference")
    answers = {}
    for a in fit.ORDER:
        raw, signal, *_ = z.checked(PANEL, a)
        if len(raw) != data.N or first[1] != signal:
            raise ValueError("Lost upstream signal or response")
        answers[a] = raw
    study.validate(answers)
    return answers


study.verify = trial.verify = verify


def logic(c, p):
    fit.checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, fit.BASE)[:2]
    if (
        before != old.sessions.test.stage(c, p).checked(p, fit.BASE)[:2]
        or before != z.checked(p, fit.RESET)[:2]
        or any(z.checked(p, m)[1] != before[1] for m in fit.EDITS)
    ):
        raise ValueError("Changed unaided control")


sessions.verify_logic = logic


def jobs(c):
    for j in list(study.jobs(c))[1:]:
        if "-reply-" in j.key:
            parent = old.trial.marker(c)
        elif "-session-" in j.key:
            parent = old.sessions.engine.marker(c)
        else:
            parent = old.sessions.test.marker(c, j.command[-1])
        yield replace(
            j,
            key=j.key.replace("evidence-reader-", "operator-depth-"),
            requires=(*j.requires, parent),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key, *args = sys.argv[1:]
        if key == "reply":
            trial.run(c, *args)
        elif key in sessions.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
