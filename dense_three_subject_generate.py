"""Generate both field orders with the pre-digit, current and partial models."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_subject_apply as fit
import dense_three_subject_trial as parent
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

old = parent.study
runner = fit
ROOT = fit.ROOT
SCRIPT = Path(__file__)
PANEL = "date-source-fields"
data = fit.s.panel
REF = ROOT / "teacher.json"
study = isolated(old)
study.ROOT, study.SCRIPT, study.runner = ROOT, SCRIPT, runner
study.PANEL = PANEL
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
    fit.BEFORE,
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


trial.PANEL = PANEL
trial.trial.PANELS = (PANEL,)


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unexpected field comparison")
    earlier = old.trial.inputs(old.PANEL)
    if [v[2:] for v in earlier] != data.before():
        raise ValueError("Unmatched history order")
    return earlier + data.inputs()


trial.trial.inputs = trial.inputs = inputs


@cache
def teacher():
    z = isolated(data.data.source.reference)
    z.N, z.DEST, z.exam = data.N, REF, data.exam
    prev = z.config
    z.config = lambda: {
        **prev(),
        "fields": read(data.READY)["digest"],
        "trial": checksum(SCRIPT),
    }
    check = z.checked
    z.checked = lambda file=REF: check(file)
    return z


def reference():
    from campaign import Work

    return Work(
        "subject-map-field-teacher",
        REF,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (data.READY, fit.marker(fit.f.CUTS[0])),
    )


def verify(c):
    fit.checked(c)
    z = trial.stage(c)
    first = z.checked(PANEL, fit.BASE)
    parent_raw, parent_signals, *_ = old.trial.stage(c).checked(old.PANEL, fit.BASE)
    if (
        first[0][: data.N] != parent_raw
        or first[1][: data.N] != parent_signals
        or any(z.checked(PANEL, m)[1] != first[1] for m in fit.ORDER)
    ):
        raise ValueError("Changed earlier replies or comparison")
    raw = {a: z.checked(PANEL, a)[0] for a in fit.ORDER}
    if (
        not all(len(v) == 2 * data.N for v in raw.values())
        or raw[fit.BASE] != raw[fit.RESET]
    ):
        raise ValueError("Incomplete replies or failed rollback")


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
            key=j.key.replace("evidence-reader-", "subject-map-full-"),
            requires=(
                *j.requires,
                parent,
                data.READY,
                REF,
                runner.native(runner.LOGIC).BUILD,
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["teacher"]:
            teacher().run()
            sys.exit(0)
        c, key, *args = sys.argv[1:]
        if key == "reply":
            trial.run(c, *args)
        elif key in sessions.logic.PANELS:
            sessions.independent(c, key)
        else:
            sessions.run(c, key)
