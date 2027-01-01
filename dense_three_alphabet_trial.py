"""Measure the effect of learned alphabet projections on unrestricted generation."""

import sys
from functools import cache
from pathlib import Path

import dense_three_alphabet_fit as fit
import dense_three_alphabet_runner as runner
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
prior, cap = fit.prior, fit.cap
physical, words = prior.physical, prior.words
parent = words.models.parent.base
fresh = parent.fresh
REPLAY = fresh.PANEL
PANELS = (*prior.PANELS, REPLAY)
ROOT = fit.ROOT / "generation"


@cache
def inputs(p):
    if p not in PANELS:
        raise ValueError("Unknown panel")
    seq = fresh.requests(p) if p == REPLAY else prior.inputs(p)
    if len(seq) != (fresh.N if p == REPLAY else cap.twin.N) or any(
        r[:2] != [0, 0] for r in seq
    ):
        raise ValueError("External input")
    return seq


@cache
def stage(c, p):
    if p not in PANELS or c not in cap.CUTS:
        raise ValueError("Unregistered trial")
    z = isolated(parent).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT / c, {p: fit.ORDER}, p
    z.runner = runner.native(runner.LOGIC)
    z.gain.BASE, z.gain.RESET = fit.BASE, fit.RESET
    z.fit.deployment = lambda a: physical.engine().deployment(c)
    z.gain.head = z.fit.head = lambda a: fit.head(c, a)
    z.requests = inputs

    def config(panel, a):
        if panel != p or a not in fit.ORDER:
            raise ValueError("Unknown deployment")
        return {
            **physical.engine().config(words.models.CROSS, c),
            "script": checksum(SCRIPT),
            "native": z.runner.built(),
            "alphabet": read(fit.marker(c))["digest"],
            "arm": a,
            "panel": p,
            "cut": c,
            "head": checksum(fit.head(c, a)),
            "inputs": digest(inputs(p)),
            "source": read(fresh.READY if p == REPLAY else words.data.READY)["digest"],
        }

    z.config = config
    return z


def marker(c, p):
    return stage(c, p).marker(p, fit.RESET)


def verify(c, p):
    fit.checked(c)
    z = stage(c, p)
    old = z.checked(p, fit.BASE)[:2]
    if p in prior.PANELS and old != prior.stage(c, p).checked(p, fit.old.TRANSPORT)[:2]:
        raise ValueError("Zero residual changed the earlier generation")
    if old != z.checked(p, fit.RESET)[:2]:
        raise ValueError("Rollback failed")
    for a in fit.EDITS:
        if z.checked(p, a)[1] != old[1]:
            raise ValueError("Format affected original decision")


def run(c, p):
    initial = fit.checked(c)
    z = stage(c, p)
    with physical.engine().active(c):
        for a in fit.ORDER:
            z.run(p, a)
            raw, signals, sec, rss = z.checked(p, a)
            if signals != z.checked(p, fit.BASE)[1]:
                raise ValueError("Unexpected change to comparison")
            print(
                "Alphabet", c, p, a, len(raw), round(sec, 2), round(rss, 1), flush=True
            )
    verify(c, p)
    if initial != fit.checked(c):
        raise ValueError("Weights changed")
    print("Verified comparison and rollback", c, p, flush=True)


def jobs(c):
    from campaign import Work

    yield fit.job(c)
    deps = [
        fit.marker(c),
        runner.native(runner.LOGIC).BUILD,
        words.data.READY,
        words.data.DEST,
    ]
    for p in PANELS:
        if p == REPLAY:
            deps.extend((fresh.READY, fresh.DEST))
        else:
            deps.append(prior.marker(c, p))
        yield Work(
            "alphabet-" + p + "-" + c,
            marker(c, p),
            (*cap.twin.job(cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c, p),
            tuple(deps),
        )
        deps.append(marker(c, p))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
