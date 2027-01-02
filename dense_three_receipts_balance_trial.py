"""Independent full-vocabulary deployment of the key edits and the repeated unrelated control."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_balance as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
p = fit.panels
test = p.source(p.TEST)
t, r, n = p.t, fit.s.trial, p.n
ROOT = p.ROOT / "decode"
LATE = r.f.LATE
OTHER = r.fit.OTHER
ORDER = (LATE, *fit.ARMS, OTHER, t.RESTORE)
PREVIEW = (LATE, fit.KEEP, fit.SHAM, t.RESTORE)
REPEAT, MIXED = TASKS = ("new", "mixed")


def head(a):
    if a in (LATE, t.RESTORE, OTHER):
        return r.head(a)
    return fit.head(a)


@cache
def stage(task):
    if task not in TASKS:
        raise ValueError("Unknown panel")
    m = isolated(r).stage()
    m.ROOT = ROOT / task
    m.SCRIPT = SCRIPT
    if task == REPEAT:
        m.q = test.study()
    m.fit = SimpleNamespace(
        ARMS=ORDER,
        head=head,
        DONE=fit.DONE,
        checked=fit.checked,
        COUNT=fit.COUNT,
        SIZE=fit.SIZE,
    )
    m.ORDER = ORDER if task == REPEAT else tuple(a for a in ORDER if a != OTHER)
    m.PILOT = PREVIEW if task == REPEAT else ()
    m.SAMPLE = test.SIZE
    return m


def checked(task, device, a):
    if a == OTHER:
        r.fit.checked()
    data = stage(task).checked(device, a)
    if task == REPEAT:
        if [v for form in test.TEST for v in data[form][3]] != test.checked():
            raise ValueError("Changed test inputs")
        if any(len(x[1]) != 2 * test.SIZE or x[2] for x in data.values()):
            raise ValueError("Wrong session length")
    else:
        for form, base in r.checked(device, LATE).items():
            sample = data[form]
            starts = len(base[1])
            if sample[3][:starts] != base[3][:starts] or (
                a in (LATE, t.RESTORE) and sample[:5] != base[:5]
            ):
                raise ValueError("Drift from mixed controls")
    return data


def run(task, device, a):
    if a == OTHER:
        r.fit.checked()
    stage(task).run(device, a)
    checked(task, device, a)


def jobs():
    from campaign import Work

    yield from p.jobs()
    yield fit.job()
    prev = fit.DONE
    start = n.z.trial.prior.job()
    for task in TASKS:
        for a in stage(task).ORDER:
            dest = stage(task).marker(t.GPU, a)
            yield replace(
                start,
                key=f"receipts-open-balance-{task}-{a}",
                marker=dest,
                command=(*start.command[:-2], SCRIPT.name, task, t.GPU, a),
                requires=(prev, test.DONE, r.stage().marker(t.GPU, t.RESTORE)),
            )
            prev = dest
    yield Work(
        "receipts-open-balance-cpu",
        stage(REPEAT).marker(t.CPU, t.RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (fit.DONE, test.DONE, r.stage().marker(t.CPU, t.RESTORE)),
    )
    yield p.teacher_job()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in PREVIEW:
                run(REPEAT, t.CPU, a)
        else:
            run(*sys.argv[1:])
