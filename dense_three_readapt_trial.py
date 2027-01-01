"""Run matched, frozen and deliberately exchanged readers on the same physical files."""

import sys
from functools import cache
from pathlib import Path

import dense_three_readapt_fit as fit
import dense_three_repay as paid
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cap, physical = fit.cap, fit.cap.physical
words = physical.words
PANELS = words.data.PANELS
ROOT = cap.ROOT / "independent"


@cache
def inputs(p):
    seq = words.inputs(p)
    if len(seq) != words.data.prior.N or any(x[:2] != [0, 0] for x in seq):
        raise ValueError("External intervention")
    return seq


@cache
def stage(c, p):
    if p not in PANELS or c not in cap.CUTS:
        raise ValueError("Unknown readout comparison")
    z = isolated(words.models.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT / c, {p: fit.ORDER}, p
    z.runner = physical.runner.native(physical.runner.LOGIC)
    z.gain.BASE, z.gain.RESET = fit.BASE, fit.RESET
    z.fit.deployment = lambda a: physical.engine().deployment(c)
    z.fit.head = z.gain.head = lambda a: fit.head(c, a)
    z.requests = inputs

    def config(panel, a):
        if panel != p or a not in fit.ORDER:
            raise ValueError("Unregistered reader")
        return {
            **physical.engine().config(words.models.CROSS, c),
            "script": checksum(SCRIPT),
            "native": z.runner.built(),
            "reader": read(fit.marker(c))["digest"],
            "arm": a,
            "cut": c,
            "panel": p,
            "head": checksum(fit.head(c, a)),
            "source": read(words.data.READY)["digest"],
            "inputs": digest(inputs(p)),
        }

    z.config = config
    return z


def marker(c, p):
    return stage(c, p).marker(p, fit.RESET)


def verify(c, p):
    fit.checked(c)
    z = stage(c, p)
    old = z.checked(p, fit.BASE)[:2]
    if z.checked(p, fit.RESET)[:2] != old:
        raise ValueError("Original reader did not reproduce")
    if (
        physical.marker(p, physical.RESET).exists()
        and physical.study().stage(p).checked(p, c)[:2] != old
    ):
        raise ValueError("Frozen reader differs from original cut")
    if c == paid.PLAIN:
        prior = paid.stage(p).checked(p, paid.PLAIN)
        if any(
            old[k][i] != prior[k][j]
            for k in (0, 1)
            for j, i in enumerate(paid.indices(p))
        ):
            raise ValueError("Earlier held subset differs")
    for a in fit.EDITS:
        z.checked(p, a)


def run(c, p):
    initial = fit.checked(c)
    z = stage(c, p)
    with physical.engine().active(c):
        for a in fit.ORDER:
            z.run(p, a)
            raw, signals, sec, rss = z.checked(p, a)
            print(
                "Readout",
                c,
                p,
                a,
                len(raw),
                len(signals),
                round(sec, 2),
                round(rss, 1),
                flush=True,
            )
    verify(c, p)
    if fit.checked(c) != initial:
        raise ValueError("Reader changed during test")
    print("Confirmed responses, signals and rollback", c, p, flush=True)


def jobs(c):
    from campaign import Work

    yield fit.job(c)
    deps = [
        fit.marker(c),
        words.data.READY,
        words.data.DEST,
        physical.runner.native(physical.runner.LOGIC).BUILD,
    ]
    for p in PANELS:
        if c == paid.PLAIN:
            deps.append(paid.marker(p))
        if p == PANELS[0]:
            deps.append(physical.marker(p, physical.RESET))
        yield Work(
            "readapt-" + p + "-" + c,
            marker(c, p),
            (*cap.twin.job(cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c, p),
            tuple(deps),
        )
        deps.append(marker(c, p))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
