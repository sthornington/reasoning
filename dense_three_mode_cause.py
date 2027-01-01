"""Swap only the first comparison between two compact students on identical inputs."""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gap_fresh as fresh
import dense_three_mode_trial as base
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
logic = fresh.logic
ROOT = base.fit.ROOT / "handoff"
LATE, RIDGE = base.fit.BASE, base.fit.FULL
SELF, BACK, FORWARD, RESET = ORDER = ("self", "back", "forward", "reopen")
# First entry is the file used for every token, second supplies only the initial scalar.
ARMS = {
    SELF: (RIDGE, RIDGE),
    BACK: (RIDGE, LATE),
    FORWARD: (LATE, RIDGE),
    RESET: (RIDGE, None),
}


def records(arm):
    return base.stage().checked(base.PANEL, arm)


def force(seq, h):
    if len(seq) != len(h) or not all(map(math.isfinite, h)):
        raise ValueError("Incomplete intervention")
    return [
        [1, logic.WORD.unpack(logic.FLOAT.pack(v))[0], *x]
        for x, v in zip(seq, h, strict=True)
    ]


@cache
def requests(a):
    donor = ARMS[a][1]
    return (
        fresh.requests(base.PANEL)
        if donor is None
        else force(fresh.checked(), records(donor)[1])
    )


@cache
def stage():
    z = isolated(base)
    z.ROOT, z.SCRIPT = ROOT, SCRIPT
    z.fit = SimpleNamespace(**vars(base.fit))
    z.fit.ORDER = ORDER
    z.fit.deployment = lambda a: base.fit.deployment(ARMS[a][0])
    z.fresh = SimpleNamespace(**vars(fresh))
    z.fresh.requests = requests
    s = z.stage()
    s.ARMS = {a: (a,) for a in ORDER}
    cfg = s.config
    s.config = lambda p, a: {
        **cfg(p, a),
        "engine": checksum(base.SCRIPT),
        "earlier": [
            read(base.marker(base.PANEL, k))["digest"]
            for k in (LATE, RIDGE, base.fit.RESET)
        ],
    }
    check = s.checked

    @cache
    def verified(p, a, file=None):
        if p != a:
            raise ValueError("Unexpected comparison")
        rec = check(p, a, file)
        old = records(ARMS[a][0])
        if rec[1] != old[1] or (a in (SELF, RESET) and rec[0] != old[0]):
            raise ValueError("Upstream activation or control changed")
        return rec

    s.checked = verified
    return s


def marker(a):
    return stage().marker(a, a)


def jobs():
    from campaign import Work

    deps = [base.marker(base.PANEL, a) for a in (LATE, RIDGE, base.fit.RESET)]
    for a in ORDER:
        yield Work(
            "mode-swap-" + a,
            marker(a),
            (*base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, a),
            tuple(deps),
        )
        deps.append(marker(a))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        stage().run(arm, arm)
