"""Run the prompt attention variants, unchanged 11-block control and exact rollback."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_attend as b
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit, t, k, n = b.fit, b.t, b.k, b.n
ROOT = k.ROOT / "decode"
ORDER = (t.SHORT, *fit.ARMS, t.RESTORE)


@cache
def stage():
    m = isolated(t)
    m.ROOT = ROOT
    m.SCRIPT = SCRIPT
    m.trace = isolated(t.trace)
    m.b = m.trace.b = b
    m.fit = fit
    m.ORDER = m.PILOT = ORDER
    m.LONG = t.SHORT
    m.variant = lambda a: t.z.EDGE
    return m


def checked(device, a):
    s = stage()
    result = s.checked(device, a)
    for split, base in t.checked(device, t.SHORT).items():
        data = result[split]
        starts = len(base[1])
        if data[3][:starts] != base[3][:starts]:
            raise ValueError("Input token drift")
        if a in (t.SHORT, t.RESTORE) and data[:5] != base[:5]:
            raise ValueError("Changed baseline decoder")
    return result


def run(device, a):
    stage().run(device, a)
    checked(device, a)


def jobs():
    from campaign import Work

    yield from k.jobs()
    yield b.job()
    yield fit.job()
    prev = fit.DONE
    start = n.z.trial.prior.job()
    for a in ORDER:
        dest = stage().marker(t.GPU, a)
        yield replace(
            start,
            key="receipts-open-attend-" + a,
            marker=dest,
            command=(*start.command[:-2], SCRIPT.name, t.GPU, a),
            requires=(prev, b.native.BUILD, t.marker(t.GPU, t.RESTORE)),
        )
        prev = dest
    yield Work(
        "receipts-open-cpu-attend",
        stage().marker(t.CPU, t.RESTORE),
        ("flock", ".local/open-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (fit.DONE, b.native.BUILD, t.marker(t.CPU, t.RESTORE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [t.CPU]:
            for a in ORDER:
                run(t.CPU, a)
        else:
            run(*sys.argv[1:])
