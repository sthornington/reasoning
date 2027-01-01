"""Score repairs with no donor present and identical comparison-file budgets."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_relearn_fit as fitted
import dense_three_stream_trial as stream
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = fitted.cap.ROOT / "trials"
source = fitted.cap.trial
parent = stream.parent
REPLAY, CROSS, TOOLS = PANELS = stream.PANELS
BASE, RESET = source.fit.BASE, source.fit.RESET
RAW = fitted.RAW
ORDER = (BASE, RAW, *fitted.METHODS, RESET)


def model(cut, a):
    if cut not in fitted.CUTS or a not in ORDER:
        raise ValueError("Unknown repaired student")
    return BASE if a in (BASE, RESET) else cut


def head(cut, a):
    model(cut, a)
    return fitted.head(cut, RAW if a in (BASE, RESET) else a)


@cache
def engine(cut):
    def checked():
        fitted.checked(cut)
        files = source.fit.checked()["files"]
        return {"files": {a: files[model(cut, a)] for a in ORDER[:-1]}}

    z = isolated(stream)
    z.SCRIPT, z.ROOT = SCRIPT, ROOT / cut
    z.fit = SimpleNamespace(
        SCRIPT=fitted.SCRIPT,
        READY=fitted.marker(cut),
        pack=source.fit.pack,
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        local=fitted.local,
        checked=checked,
        opened=lambda a: source.fit.opened(model(cut, a)),
        head=lambda a: head(cut, a),
    )
    cfg = z.config

    def config(p, a):
        return {
            **cfg(p, a),
            "physical": read(source.fit.READY)["digest"],
            "loader": checksum(source.SCRIPT),
            "runtime": checksum(stream.SCRIPT),
            "cut": cut,
        }

    z.config = config
    return z


def marker(p, cut, a):
    return engine(cut).marker(p, a)


def jobs(p, cut):
    from campaign import Work

    if p not in PANELS:
        raise ValueError("Unknown repair assessment")
    deps = [
        fitted.marker(cut),
        parent.marker(p, parent.fit.RESET),
        parent.marker(p, parent.fit.FULL),
        stream.runner.native(stream.runner.LOGIC).BUILD,
        stream.runner.native(TOOLS).BUILD,
    ]
    if p == CROSS:
        deps.extend((parent.crossed.cases.DEST, source.marker(CROSS, cut)))
    else:
        deps.append(marker(CROSS, cut, RESET))
        if p == REPLAY:
            deps.append(parent.base.fresh.DEST)
    for a in ORDER:
        path = marker(p, cut, a)
        yield Work(
            "relearn-" + p + "-" + cut + "-" + a,
            path,
            (*parent.base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, cut, a),
            tuple(deps),
        )
        deps.append(path)


def run(p, cut, a):
    if p not in PANELS:
        raise ValueError("Unknown panel")
    z = engine(cut)
    z.run(p, a)
    if p == CROSS and a == RAW:
        got = z.experiment().stage(p).checked(p, a)[:2]
        prior = source.experiment().stage(p).checked(p, cut)[:2]
        if got != prior:
            raise ValueError("Raw reference changed on reopen")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
