"""Test independent generation on each wording, new graphs, transfer and tools."""

import sys
from pathlib import Path

import dense_three_detour_trial as graphs
import dense_three_rephrase_fit as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
prior = fit.inputs.selected.trial
trial = isolated(fit.inputs.selected.source)
trial.SCRIPT, trial.ROOT = SCRIPT, fit.ROOT.parent / "runs"
trial.fit = fit
trial.ORDER = (trial.BASE, *fit.ORDER)
words = trial.WORDS
JOINT = fit.factors.JOINT


def calibration():
    for cut in fit.CUTS:
        yield fit.job(cut)


def pairs():
    """Read both descriptions of an intervention consecutively."""
    from campaign import Work

    order = (
        JOINT,
        fit.BASE,
        fit.ORIGINAL,
        fit.factors.GATE,
        fit.factors.VALUE,
        fit.factors.HYBRID,
        fit.factors.SIGNAL,
        fit.factors.SHUFFLE,
        fit.RESET,
    )
    if set(order) != set(fit.ORDER):
        raise ValueError("Missing control")
    for cut in fit.CUTS:
        deps = [
            fit.marker(cut),
            trial.wording.data.READY,
            *(prior.marker(p, cut, fit.RESET) for p in words),
        ]
        for a in order:
            for p in words:
                path = trial.marker(p, cut, a)
                yield Work(
                    "paired-edit-" + p + "-" + cut + "-" + a,
                    path,
                    (
                        *fit.prior.parent.base.cut.fit.t.j.c.d.job().command[:-2],
                        SCRIPT.name,
                        p,
                        cut,
                        a,
                    ),
                    tuple(deps),
                )
                deps.append(path)


def jobs(p):
    from campaign import Work

    if p not in (trial.REPLAY, trial.TOOLS):
        raise ValueError("Unknown replication")
    for j in trial.jobs(p):
        yield Work(
            j.key.replace("twin-", "paired-edit-", 1), j.marker, j.command, j.requires
        )


other = isolated(graphs)
other.SCRIPT, other.ROOT = SCRIPT, fit.ROOT.parent / "new-graphs"
other.previous, other.fit = trial, fit
other.ORDER = (
    trial.BASE,
    fit.BASE,
    fit.ORIGINAL,
    JOINT,
    fit.factors.HYBRID,
    fit.factors.SHUFFLE,
    trial.RESET,
)


def external():
    from campaign import Work

    for j in other.trials():
        p, cut, _ = j.command[-3:]
        yield Work(
            "paired-" + j.key,
            j.marker,
            j.command,
            (
                *j.requires,
                fit.marker(cut),
                graphs.marker(p, cut, trial.RESET),
                trial.marker(words[1], cut, trial.RESET),
            ),
        )


def verify(p, cut):
    if p in words:
        trial.verify(p, cut)
        z, old = trial.stage(p, cut), prior.stage(p, cut)
    elif p in other.data.PANELS:
        other.verify(p, cut)
        z, old = other.stage(p, cut), graphs.stage(p, cut)
    else:
        trial.verify(p, cut)
        return
    for a in (fit.BASE, fit.ORIGINAL):
        if z.checked(p, a)[:2] != old.checked(p, a)[:2]:
            raise ValueError("Reopened control changed")


def run(p, cut, a):
    fit.checked(cut)
    if p in other.data.PANELS:
        other.run(p, cut, a)
    elif p in trial.PANELS:
        trial.run(p, cut, a)
    else:
        raise ValueError("Unexpected independent test")
    if a == trial.RESET:
        verify(p, cut)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
