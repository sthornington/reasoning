"""Independent free decoding under a controlled internal prompt repeat."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_twice as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
b, t, n = fit.b, fit.t, fit.n
ORDER = (*fit.ARMS, t.RESTORE)
PILOT = (fit.ONE, fit.FIRST, fit.LAST, t.RESTORE)
SAMPLE = 8


@cache
def stage(task):
    m = isolated(b).stage(task)
    m.ROOT = fit.ROOT / "generation" / task
    m.SCRIPT = SCRIPT
    m.b = m.trace.b = fit
    m.fit = SimpleNamespace(
        ARMS=ORDER,
        head=fit.head,
        DONE=fit.DONE,
        checked=fit.checked,
        COUNT=fit.COUNT,
        SIZE=fit.SIZE,
    )
    m.ORDER = ORDER
    m.PILOT = PILOT if task == b.REPEAT else ()
    m.SAMPLE = SAMPLE
    m.LONG = fit.ONE
    return m


def checked(task, device, a):
    values = stage(task).checked(device, a)
    prior = b.stage(task)
    if task == b.REPEAT:
        ids = b.test.checked()
        steps = 2 * b.test.SIZE
        for i, form in enumerate(b.test.TEST):
            sample = values[form]
            limit = 2 * SAMPLE if device == t.CPU else steps
            if sample[2] or sample[3] != ids[i * steps : i * steps + limit]:
                raise ValueError("Different externally supplied context")
    elif task == b.MIXED:
        for form, orig in b.r.checked(device, b.LATE).items():
            k = len(orig[1])
            if values[form][3][:k] != orig[3][:k]:
                raise ValueError("Prompt drift")
    else:
        raise ValueError("Unknown replay request")
    if a in (fit.ONE, b.LATE, t.RESTORE) and prior.marker(device, t.RESTORE).exists():
        for form, old in b.checked(
            task, device, fit.ONE if a == t.RESTORE else a
        ).items():
            sample = values[form]
            count = len(sample[1])
            if sample[4] != old[4][:count] and task == b.REPEAT:
                raise ValueError("Different single-pass outputs")
            if task == b.MIXED and old[:5] != sample[:5]:
                raise ValueError("Changed mixed baseline")
    return values


def run(task, device, a):
    stage(task).run(device, a)
    checked(task, device, a)


def jobs():
    from campaign import Work

    yield fit.job()
    start = n.z.trial.prior.job()
    prev = fit.DONE
    for task in b.TASKS:
        for a in ORDER:
            dest = stage(task).marker(t.GPU, a)
            yield replace(
                start,
                key=f"receipts-open-replay-{task}-{a}",
                marker=dest,
                command=(*start.command[:-2], SCRIPT.name, task, t.GPU, a),
                requires=(prev, b.stage(task).marker(t.GPU, t.RESTORE)),
            )
            prev = dest
    yield Work(
        "receipts-open-replay-cpu",
        stage(b.REPEAT).marker(t.CPU, t.RESTORE),
        ("flock", ".local/replay-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (fit.DONE, b.test.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in PILOT:
                run(b.REPEAT, t.CPU, a)
        else:
            run(*sys.argv[1:])
