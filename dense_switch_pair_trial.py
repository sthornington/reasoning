"""Use the original prompts, parser, tool access and exact reply rollback."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_switch_pair as a
import dense_switch_replay as v
from binding_portable import checksum

SCRIPT = Path(__file__)
ROOT = a.ROOT / "trials"


@cache
def replay():
    b = v.j.d.previous.isolate(v)
    b.ROOT = ROOT
    b.r = SimpleNamespace(READY=a.READY, MODES=tuple(a.MODES), deployment=a.deployment)
    old = b.stamp

    def stamp():
        return {**old(), "product_trial": checksum(SCRIPT)}

    b.stamp = stamp
    return b


def jobs(mode):
    from campaign import Work

    b = replay()
    for m in (*a.MODES, v.c.RESET):
        needs = [a.READY, b.marker(v.c.BASE, mode), v.old.marker(v.c.RESET)]
        if mode != v.SHORT:
            needs.append(b.marker(v.c.RESET))
        if mode == v.LONG:
            needs.append(v.old.marker(v.c.RESET, mode))
        if m == v.c.RESET:
            needs.extend(b.marker(k, mode) for k in a.MODES)
        yield Work(
            "forms-pair-" + b.marker(m, mode).stem,
            b.marker(m, mode),
            (*v.j.c.d.job().command[:-2], SCRIPT.name, mode, m),
            tuple(dict.fromkeys(needs)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        trial = replay().stage()
        if mode == v.TOOLS:
            trial.t.tools(m)
        else:
            trial.run(m, mode)
