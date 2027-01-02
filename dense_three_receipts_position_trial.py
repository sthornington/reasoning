"""Generate complete codes for every order, with new prompts and frozen weights."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_position as pos
from dense_action_parent import isolated

SCRIPT = Path(__file__)
p, t, s = pos.p, pos.p.t, pos.s
r = s.trial
ROOT = p.ROOT / "generation"
ORDER = (*s.MODELS, t.RESTORE)
PREVIEW = (r.f.LATE, r.fit.PAIRED, t.RESTORE)


@cache
def stage():
    m = isolated(r).stage()
    m.ROOT = ROOT
    m.SCRIPT = SCRIPT
    m.q = p.study()
    m.ORDER, m.PILOT = ORDER, PREVIEW
    m.SAMPLE = p.SIZE
    return m


def checked(device, a):
    data = stage().checked(device, a)
    if [v for form in p.TEST for v in data[form][3]] != p.checked():
        raise ValueError("Wrong register requests")
    if any(len(x[1]) != 2 * p.SIZE or x[2] for x in data.values()):
        raise ValueError("Wrong register turns")
    return data


def run(device, a):
    stage().run(device, a)
    checked(device, a)


def jobs():
    from campaign import Work

    yield p.job()
    yield pos.job()
    prev = pos.DONE
    start = r.n.z.trial.prior.job()
    for a in ORDER:
        dest = stage().marker(t.GPU, a)
        yield replace(
            start,
            key="receipts-open-order-" + a,
            marker=dest,
            command=(*start.command[:-2], SCRIPT.name, t.GPU, a),
            requires=(prev, r.stage().marker(t.GPU, t.RESTORE)),
        )
        prev = dest
    yield Work(
        "receipts-open-cpu-order",
        stage().marker(t.CPU, t.RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (pos.DONE, r.stage().marker(t.CPU, t.RESTORE)),
    )
    yield p.teacher_job()


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in PREVIEW:
                run(t.CPU, a)
        else:
            run(*sys.argv[1:])
