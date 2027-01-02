"""Independently deploy the edited query matrices and restore the original late weights."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_refit as fit
import dense_three_receipts_retrieve as r
from dense_action_parent import isolated

SCRIPT = Path(__file__)
t, f, n = r.t, r.fit, r.n
ROOT = fit.ROOT / "generation"
ORDER = (f.LATE, *fit.ARMS, t.RESTORE)


def head(a):
    return f.head(f.LATE) if a in (f.LATE, t.RESTORE) else fit.head(a)


@cache
def stage():
    m = isolated(t)
    m.ROOT = ROOT
    m.SCRIPT = SCRIPT
    m.trace = isolated(t.trace)
    m.b = m.trace.b = r.b
    m.fit = SimpleNamespace(
        ARMS=ORDER,
        head=head,
        DONE=fit.DONE,
        checked=fit.checked,
        COUNT=fit.COUNT,
        SIZE=fit.SIZE,
    )
    m.ORDER = m.PILOT = ORDER
    m.LONG = f.LATE
    m.variant = lambda a: t.z.EDGE
    return m


def checked(device, a):
    data = stage().checked(device, a)
    for s, base in r.checked(device, f.LATE).items():
        sample = data[s]
        starts = len(base[1])
        if sample[3][:starts] != base[3][:starts]:
            raise ValueError("Input difference in query trial")
        if a in (f.LATE, t.RESTORE) and sample[:5] != base[:5]:
            raise ValueError("Changed retrieval baseline")
    return data


def run(device, a):
    stage().run(device, a)
    checked(device, a)


def jobs():
    from campaign import Work

    yield fit.job()
    prev = fit.DONE
    start = n.z.trial.prior.job()
    for a in ORDER:
        dest = stage().marker(t.GPU, a)
        yield replace(
            start,
            key="receipts-open-query-" + a,
            marker=dest,
            command=(*start.command[:-2], SCRIPT.name, t.GPU, a),
            requires=(prev, r.stage().marker(t.GPU, t.RESTORE)),
        )
        prev = dest
    yield Work(
        "receipts-open-cpu-query",
        stage().marker(t.CPU, t.RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (fit.DONE, r.stage().marker(t.CPU, t.RESTORE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in ORDER:
                run(t.CPU, a)
        else:
            run(*sys.argv[1:])
