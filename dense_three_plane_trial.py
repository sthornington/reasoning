"""Independent answers with a low-rank change after the comparison, then restore."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_plane_fit as fitted
import dense_three_plane_runner as runner
import dense_three_relearn_trial as prior
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fitted.ROOT.parent / "trials"
BASE, RESET, RAW, ORDER = fitted.BASE, fitted.RESET, fitted.RAW, fitted.ORDER
parent = prior.parent
REPLAY, CROSS, TOOLS = PANELS = prior.PANELS


@cache
def engine(cut):
    def which(a):
        if a not in ORDER:
            raise ValueError("Unknown output repair")
        return BASE if a in (BASE, RESET) else cut

    def checked():
        fitted.checked(cut)
        files = prior.source.fit.checked()["files"]
        return {"files": {a: files[which(a)] for a in ORDER[:-1]}}

    z = isolated(prior.stream)
    z.SCRIPT, z.ROOT, z.runner = SCRIPT, ROOT / cut, runner
    z.fit = SimpleNamespace(
        SCRIPT=fitted.SCRIPT,
        READY=fitted.marker(cut),
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        pack=prior.source.fit.pack,
        local=fitted.prior.local,
        checked=checked,
        opened=lambda a: prior.source.fit.opened(which(a)),
        head=lambda a: fitted.head(cut, a),
    )
    cfg = z.config

    def config(p, a):
        return {
            **cfg(p, a),
            "cut": cut,
            "runtime": checksum(prior.stream.SCRIPT),
            "comparison": checksum(prior.SCRIPT),
        }

    z.config = config
    return z


def marker(p, cut, a):
    return engine(cut).marker(p, a)


def verify(cut, p):
    if p == TOOLS:
        z = engine(cut).experiment().evidence()
        base = prior.engine(cut).experiment().evidence()
        z.checked(RESET)
        for a, b in ((BASE, BASE), (RAW, fitted.solver.SIGNAL)):
            got, old = z.checked(a), base.checked(b)
            if got[:2] != old[:2] or got[4] != old[4]:
                raise ValueError("Zero correction changed a tool control")
        return
    z = engine(cut).experiment().stage(p)
    z.checked(p, RESET)
    prev = prior.engine(cut).experiment().stage(p)
    for a, b in ((BASE, BASE), (RAW, fitted.solver.SIGNAL)):
        if z.checked(p, a)[:2] != prev.checked(p, b)[:2]:
            raise ValueError("Zero correction changed a response")
    for a in fitted.METHODS:
        if z.checked(p, a)[1] != z.checked(p, RAW)[1]:
            raise ValueError("Residual intervention changed earlier comparison")


def jobs(p, cut):
    from campaign import Work

    if p not in PANELS:
        raise ValueError("Unknown task")
    deps = [
        fitted.marker(cut),
        prior.marker(p, cut, RESET),
        *(runner.native(k).BUILD for k in runner.KINDS),
    ]
    if p != CROSS:
        deps.append(marker(CROSS, cut, RESET))
    for a in ORDER:
        path = marker(p, cut, a)
        yield Work(
            "readout-" + p + "-" + cut + "-" + a,
            path,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, cut, a),
            tuple(deps),
        )
        deps.append(path)


def run(p, cut, a):
    z = engine(cut)
    z.run(p, a)
    if p != TOOLS and a in fitted.METHODS:
        old = prior.engine(cut).experiment().stage(p).checked(p, fitted.solver.SIGNAL)
        got = z.experiment().stage(p).checked(p, a)
        if got[1] != old[1] or (a == RAW and got[0] != old[0]):
            raise ValueError("Comparison drift or mismatched control")
    if a == RESET:
        verify(cut, p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
