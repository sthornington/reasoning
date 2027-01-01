"""Evaluate fixed deployment files on a prospective earlier/later observation panel."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_evidence_means as fit
import dense_three_month_test as data
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = data.ROOT / "answers"
PANEL = "month-direction"
prev = fit.old
BASE, LABEL, TEACHER, PROJECT, SHAM, WEIGHTED, RESET = ORDER = (
    "omit",
    "labels",
    "teacher",
    "project",
    "shuffled",
    "weighted",
    "rollback",
)
EDITS = ORDER[1:-1]


def head(c, m):
    if m in (BASE, LABEL, TEACHER, RESET):
        return prev.head(c, m)
    if m in (PROJECT, SHAM, WEIGHTED):
        return fit.head(c, fit.TEACHER if m == WEIGHTED else m)
    raise ValueError("Unregistered frozen arm")


def checked(c):
    fit.checked(c)
    files = {m: checksum(head(c, m)) for m in ORDER}
    if files[BASE] != files[RESET] or len(set(files.values())) != len(ORDER) - 1:
        raise ValueError("Repeated treatment")
    return files


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unexpected month comparison")
    return [[0, 0, *x] for x in data.checked()["prompts"]]


model = SimpleNamespace(
    cap=prev.time.cap,
    head=head,
    marker=fit.marker,
    ORDER=ORDER,
    EDITS=EDITS,
    BASE=BASE,
    RESET=RESET,
    checked=checked,
)
trial = isolated(prev.order.original_trial)
trial.fit, trial.PANEL, trial.SCRIPT = model, PANEL, SCRIPT
(
    trial.trial.SCRIPT,
    trial.trial.ROOT,
    trial.trial.PANELS,
    trial.trial.fit,
    trial.trial.runner,
) = (SCRIPT, ROOT, (PANEL,), model, prev.runner)
trial.inputs = trial.trial.inputs = inputs
original = trial.stage


@cache
def stage(c):
    z = original(c)
    parent = z.config
    z.config = lambda p, m: {
        **parent(p, m),
        "histories": read(data.READY)["digest"],
        "program": checksum(data.SCRIPT),
        "fits": read(fit.marker(c))["digest"],
    }
    return z


trial.stage = stage
marker = trial.marker


def validate(raw):
    if set(raw) != set(ORDER) or len(raw[BASE]) != data.N or raw[BASE] != raw[RESET]:
        raise ValueError("Unrestored deployment")
    for group in zip(*(raw[m] for m in ORDER), strict=True):
        starts = {}
        for v in group:
            if starts.setdefault(v[0][0], v) != v:
                raise ValueError("Changed continuation")


def verify(c):
    checked(c)
    z = stage(c)
    ref = z.checked(PANEL, BASE)[1]
    if any(z.checked(PANEL, m)[1] != ref for m in ORDER):
        raise ValueError("Changed upstream comparison")
    validate({m: z.checked(PANEL, m)[0] for m in ORDER})


trial.verify = verify


def jobs(c):
    from campaign import Work

    driver = prev.time.cap.twin.job(prev.time.cap.twin.CUTS[0]).command[:-2]
    deps = [
        data.READY,
        data.REF,
        fit.marker(c),
        prev.trial.marker(c),
        prev.runner.native(prev.runner.LOGIC).BUILD,
    ]
    for m in ORDER:
        dest = stage(c).marker(PANEL, m)
        yield Work(
            "month-reply-" + c + "-" + m,
            dest,
            (*driver, SCRIPT.name, c, m),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        trial.run(*sys.argv[1:])
