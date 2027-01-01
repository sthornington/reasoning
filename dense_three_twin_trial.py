"""Score teacher-vote edits independently on both wordings, transfer and tool use."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_twin_fit as fit
import dense_three_wording_trial as wording
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fit.ROOT.parent / "trials"
prior = fit.prior
BASE, RESET = prior.BASE, prior.RESET
ORDER = (BASE, *fit.ORDER)
REPLAY, TOOLS = prior.REPLAY, prior.TOOLS
WORDS = wording.data.PANELS
PANELS = (*WORDS, REPLAY, TOOLS)


@cache
def stage(p, cut):
    if p not in WORDS or cut not in fit.CUTS:
        raise ValueError("Unknown wording trial")
    z = isolated(prior.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT / cut, {p: fit.ORDER}, p
    z.runner = wording.runner.native(wording.runner.LOGIC)
    z.fit.deployment = lambda a: prior.engine(cut).deployment(fit.START)
    z.fit.head = lambda a: fit.head(cut, a)
    z.gain.BASE, z.gain.RESET = fit.BASE, fit.RESET
    z.gain.head = z.fit.head
    z.requests = wording.inputs

    def config(panel, a):
        seq = z.requests(panel)
        if panel != p or len(seq) != fit.cap.N or any(x[:2] != [0, 0] for x in seq):
            raise ValueError("Invalid generation inputs")
        fit.checked(cut)
        return {
            **prior.engine(cut).config(prior.CROSS, fit.START),
            "panel": panel,
            "arm": a,
            "head": checksum(z.fit.head(a)),
            "extension": checksum(SCRIPT),
            "program": checksum(wording.SCRIPT),
            "fit": read(fit.marker(cut))["digest"],
            "inputs": read(wording.data.READY)["digest"],
            "requests": digest(seq),
        }

    z.config = config
    return z


@cache
def engine(cut):
    def which(a):
        if a not in ORDER or cut not in fit.CUTS:
            raise ValueError("Unknown model")
        return BASE if a in (BASE, RESET) else cut

    def checked():
        fit.checked(cut)
        files = prior.source.fit.checked()["files"]
        return {"files": {a: files[which(a)] for a in ORDER[:-1]}}

    z = isolated(prior.stream)
    z.SCRIPT, z.ROOT = SCRIPT, ROOT / cut
    z.fit = SimpleNamespace(
        SCRIPT=fit.SCRIPT,
        READY=fit.marker(cut),
        BASE=BASE,
        RESET=RESET,
        ORDER=ORDER,
        pack=prior.source.fit.pack,
        local=prior.fitted.local,
        checked=checked,
        opened=lambda a: prior.source.fit.opened(which(a)),
        head=lambda a: prior.head(cut, BASE) if which(a) == BASE else fit.head(cut, a),
    )
    cfg = z.config

    def config(p, a):
        return {
            **cfg(p, a),
            "cut": cut,
            "runtime": checksum(prior.stream.SCRIPT),
            "loader": checksum(prior.source.SCRIPT),
            "repair": checksum(prior.SCRIPT),
        }

    z.config = config
    return z


def marker(p, cut, a):
    if p not in PANELS:
        raise ValueError("Unknown evaluation")
    if p in WORDS:
        return stage(p, cut).marker(p, a)
    return engine(cut).marker(p, a)


def verify(p, cut):
    if p in WORDS:
        z = stage(p, cut)
        old = wording.stage(p).checked(p, cut + "-" + fit.START)
        for a in (fit.BASE, RESET):
            if z.checked(p, a)[:2] != old[:2]:
                raise ValueError("Changed signed comparison baseline")
        return
    z = engine(cut).experiment()
    old = prior.engine(cut).experiment()
    for a, b in ((BASE, BASE), (fit.BASE, fit.START), (RESET, RESET)):
        if p == TOOLS:
            got, ref = z.evidence().checked(a), old.evidence().checked(b)
            if got[:2] != ref[:2] or got[4] != ref[4]:
                raise ValueError("Changed tool baseline")
        elif z.stage(p).checked(p, a)[:2] != old.stage(p).checked(p, b)[:2]:
            raise ValueError("Changed transfer baseline")


def calibration():
    yield fit.cap.build_job()
    for cut in fit.CUTS:
        yield fit.cap.job(cut)
        yield fit.job(cut)


def jobs(p):
    from campaign import Work

    for cut in fit.CUTS:
        deps = [fit.marker(cut)]
        if p in WORDS:
            deps.extend((wording.data.READY, wording.marker(p, RESET)))
            if p == WORDS[1]:
                deps.append(marker(WORDS[0], cut, RESET))
        else:
            deps.extend((prior.marker(p, cut, RESET), marker(WORDS[1], cut, RESET)))
        for a in fit.ORDER if p in WORDS else ORDER:
            path = marker(p, cut, a)
            yield Work(
                "twin-" + p + "-" + cut + "-" + a,
                path,
                (
                    *prior.parent.base.cut.fit.t.j.c.d.job().command[:-2],
                    SCRIPT.name,
                    p,
                    cut,
                    a,
                ),
                tuple(deps),
            )
            deps.append(path)


def run(p, cut, a):
    if p in WORDS:
        with prior.engine(cut).active(fit.START):
            stage(p, cut).run(p, a)
    elif p in (REPLAY, TOOLS):
        engine(cut).run(p, a)
    else:
        raise ValueError("Unknown panel")
    if a == RESET:
        verify(p, cut)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
