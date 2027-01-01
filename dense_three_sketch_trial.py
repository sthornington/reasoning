"""Generate with one factorized projection and compare to the full model on reopen."""

import sys
from functools import cache
from pathlib import Path

import dense_three_local_trial as parent
import dense_three_sketch_fit as fit
import dense_three_sketch_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.cap.ROOT / "tests"
REPLAY, CROSS, TOOLS = PANELS = parent.PANELS


@cache
def experiment():
    z = isolated(parent)
    z.SCRIPT, z.ROOT, z.fit, z.runner = SCRIPT, ROOT, fit, runner
    earlier = parent.fit.FULL
    z.prior = lambda p, a: parent.marker(p, earlier)
    z.earlier = lambda p, a: parent.stage(p).checked(p, earlier)
    cfg = z.config
    z.config = lambda p, a: {
        **cfg(p, a),
        "engine": checksum(parent.SCRIPT),
        "input": checksum(fit.cap.SCRIPT),
        "decoder": checksum(runner.prior.SCRIPT),
    }
    return z


def marker(p, a):
    return experiment().marker(p, a)


def jobs(p):
    from campaign import Work

    if p not in PANELS:
        raise ValueError("Unknown sketch test")
    deps = [
        fit.READY,
        runner.native(runner.LOGIC).BUILD,
        runner.native(TOOLS).BUILD,
        parent.marker(p, parent.fit.FULL),
        parent.marker(p, parent.fit.RESET),
    ]
    if p == CROSS:
        deps.append(parent.crossed.cases.DEST)
    elif p == REPLAY:
        deps.append(parent.base.fresh.DEST)
    else:
        deps.append(marker(CROSS, fit.RESET))
    for a in fit.ORDER:
        out = marker(p, a)
        yield Work(
            "sketch-" + p + "-" + a,
            out,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(out)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        p, a = sys.argv[1:]
        if p == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            experiment().evidence().run(a)
        else:
            experiment().stage(p).run(p, a)
