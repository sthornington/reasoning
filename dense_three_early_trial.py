"""Causal test of multi-block group selections against the intact single-pass model."""

import sys
from functools import cache
from pathlib import Path

import dense_three_early_mask as fit
import dense_three_local_trial as parent
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "trials"
CROSS, TOOLS = PANELS = parent.CROSS, parent.TOOLS


@cache
def experiment():
    z = isolated(parent)
    z.SCRIPT, z.ROOT, z.fit, z.runner = SCRIPT, ROOT, fit, fit
    z.prior = lambda p, a: parent.marker(p, parent.fit.FULL)
    z.earlier = lambda p, a: parent.stage(p).checked(p, parent.fit.FULL)
    original = z.config
    z.config = lambda p, a: {
        **original(p, a),
        "decoder": checksum(fit.prior.SCRIPT),
        "reader": checksum(parent.SCRIPT),
    }
    return z


def marker(p, a):
    if p not in PANELS or a not in fit.ORDER:
        raise ValueError("Unknown causal intervention")
    return experiment().marker(p, a)


def jobs(p):
    from campaign import Work

    deps = [
        fit.READY,
        fit.native(fit.LOGIC).BUILD,
        fit.native(TOOLS).BUILD,
        parent.marker(p, parent.fit.FULL),
        parent.marker(p, parent.fit.RESET),
    ]
    if p == CROSS:
        deps.append(parent.crossed.cases.DEST)
    elif p == TOOLS:
        deps.append(marker(CROSS, fit.RESET))
    else:
        raise ValueError("Unknown intervention panel")
    for a in fit.ORDER:
        out = marker(p, a)
        yield Work(
            "early-mask-" + p + "-" + a,
            out,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(out)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, a = sys.argv[1:]
        marker(p, a)
        if p == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            experiment().evidence().run(a)
        else:
            experiment().stage(p).run(p, a)
