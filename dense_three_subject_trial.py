"""Separate relevance decisions from copying under a changed month locator."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_repeat_trial as parent
import dense_three_subject_fit as fit
from dense_action_parent import isolated

old = parent.study
runner = fit.cap.runner
ROOT = fit.ROOT
SCRIPT = Path(__file__)
PANEL = old.PANEL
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
    fit.JOINT,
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


def verify(c):
    fit.checked(c)
    z = trial.stage(c)
    first = z.checked(PANEL, fit.BASE)
    if first[:2] != old.trial.stage(c).checked(PANEL, fit.BASE)[:2] or any(
        z.checked(PANEL, m)[1] != first[1] for m in fit.ORDER
    ):
        raise ValueError("Changed residual baseline or comparison trace")
    validate({m: z.checked(PANEL, m)[0] for m in fit.ORDER})


def validate(raw):
    if set(raw) != set(fit.ORDER) or raw[fit.BASE] != raw[fit.RESET]:
        raise ValueError("Lost deployment or rollback")
    for values in zip(*(raw[k] for k in fit.ORDER), strict=True):
        v = dict(zip(fit.ORDER, values, strict=True))

        def opening(k, answers=v):
            return answers[k][0][0]

        if any(
            opening(k) != opening(fit.BASE) for k in (fit.FREEZE, fit.COPY)
        ) or opening(fit.READ) != opening(fit.JOINT):
            raise ValueError("A copy edit changed an opening")
        for a, b in ((fit.BASE, fit.READ), (fit.COPY, fit.JOINT)):
            if opening(a) == opening(b) and v[a] != v[b]:
                raise ValueError(
                    "Changed continuation with identical opening and copying policy"
                )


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
            parent = old.trial.stage(c).marker(PANEL, fit.BASE)
        elif "-session-" in j.key:
            parent = old.sessions.engine.marker(c)
        else:
            parent = old.sessions.test.marker(c, j.command[-1])
        yield replace(
            j,
            key=j.key.replace("evidence-reader-", "subject-map-"),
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
