"""Physically narrower models use one frozen copy of the five-row comparison."""

import sys
from functools import cache
from pathlib import Path

import dense_three_absorb_export as export
import dense_three_select_trial as original
import dense_three_wording_trial as words
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = export.ROOT / "runs"
fit = export.fit
stream = words.models.stream
runner = original.runner
BASE, RESET = export.BASE, export.RESET
PANELS = words.data.PANELS
PRIMARY = tuple(m + str(n) for n in fit.BUDGETS for m in (fit.PLAIN, fit.LEARNED))
ORDER = (BASE, *PRIMARY, *(k for k in export.EDITS if k not in PRIMARY), RESET)


@cache
def engine():
    z = isolated(stream)
    z.SCRIPT, z.ROOT, z.fit, z.runner = SCRIPT, ROOT, export, runner
    cfg = z.config
    z.config = lambda p, a: {
        **cfg(p, a),
        "loader": checksum(stream.SCRIPT),
        "comparison": checksum(original.SCRIPT),
        "trial": checksum(words.SCRIPT),
        "selection": checksum(fit.SCRIPT),
    }
    return z


@cache
def study():
    z = isolated(words)
    z.ROOT, z.SCRIPT = ROOT, SCRIPT
    z.runner, z.ORDER = runner, ORDER
    z.BASE, z.RESET = BASE, RESET
    z.ARMS = {a: (fit.ORIGIN, a) for a in ORDER}
    z.engine = lambda a: engine()
    stage = z.stage

    @cache
    def fixed(p):
        t = stage(p)
        t.fit.head = t.gain.head = export.head
        return t

    z.stage = fixed
    return z


def marker(p, a):
    return study().marker(p, a)


def verify(p):
    z = study().stage(p)
    expected = original.stage(p, fit.ORIGIN).checked(p, fit.selector.ONLY)
    for a in (BASE, RESET):
        if z.checked(p, a)[:2] != expected[:2]:
            raise ValueError("540 MB reference did not reproduce")
    for a in ORDER:
        z.checked(p, a)


def jobs():
    from campaign import Work

    yield Work(
        "absorb-select",
        fit.READY,
        ("flock", ".local/absorb.lock", "./run-block-cut", "--absorb"),
        (fit.plan.stats.READY, fit.fit.READY, fit.selector.marker(fit.ORIGIN)),
    )
    yield Work(
        "absorb-export",
        export.READY,
        ("flock", ".local/absorb.lock", "python3", "-B", export.SCRIPT.name),
        (fit.READY,),
    )
    for p in PANELS:
        deps = [
            export.READY,
            runner.native(runner.LOGIC).BUILD,
            words.data.READY,
            words.data.DEST,
            original.trial.marker(p, fit.ORIGIN, RESET),
        ]
        if p != PANELS[0]:
            deps.append(marker(PANELS[0], RESET))
        for a in ORDER:
            path = marker(p, a)
            yield Work(
                "absorb-" + p + "-" + a,
                path,
                (
                    *words.models.parent.base.cut.fit.t.j.c.d.job().command[:-2],
                    SCRIPT.name,
                    p,
                    a,
                ),
                tuple(deps),
            )
            deps.append(path)


def run(p, a):
    study().run(p, a)
    z = study().stage(p)
    records, signals, sec, rss = z.checked(p, a)
    if (
        a == BASE
        and (records, signals)
        != original.stage(p, fit.ORIGIN).checked(p, fit.selector.ONLY)[:2]
    ):
        raise ValueError("Changed physical baseline")
    if a == RESET:
        verify(p)
    print(
        "Verified responses and projections",
        p,
        a,
        len(records),
        round(sec, 2),
        rss,
        flush=True,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
