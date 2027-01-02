"""Test supervised directions in the same greedy decoder under both backends."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_tokens as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
t, n, root = fit.trial, fit.n, fit.ROOT
ORDER = (t.LONG, *fit.ARMS, t.RESTORE)


@cache
def stage():
    m = isolated(t)
    m.ROOT = root / "generation"
    m.SCRIPT = SCRIPT
    m.PILOT = m.ORDER = ORDER
    m.fit = SimpleNamespace(
        ARMS=fit.ARMS,
        checked=fit.checked,
        DONE=fit.DONE,
        head=fit.head,
        SIZE=fit.f.SIZE,
        COUNT=fit.f.COUNT,
    )
    return m


def jobs():
    from campaign import Work

    yield fit.job()
    prev = fit.DONE
    start = n.z.trial.prior.job()
    for a in ORDER:
        dest = stage().marker(t.GPU, a)
        yield replace(
            start,
            key="receipts-open-supervised-" + a,
            marker=dest,
            command=(*start.command[:-2], SCRIPT.name, t.GPU, a),
            requires=(prev, t.marker(t.GPU, t.RESTORE)),
        )
        prev = dest
    yield Work(
        "receipts-open-cpu-supervised",
        stage().marker(t.CPU, t.RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (fit.DONE, t.marker(t.CPU, t.RESTORE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in ORDER:
                stage().run(t.CPU, a)
        else:
            stage().run(*sys.argv[1:])
