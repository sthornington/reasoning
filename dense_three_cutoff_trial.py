"""Test stored layer 13 edits on unchanged tasks, arithmetic controls and searches."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_preference_trial as previous
import dense_three_stock_cases as stock
from binding_portable import checksum
from dense_action_parent import isolated

fit = stock.fit
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "eval"
KNOWN, STOCK, TOOLS = PANELS = (previous.NEW, "stock", previous.TOOLS)


@cache
def standard():
    z = isolated(previous)
    z.SCRIPT, z.ROOT, z.fit, z.PANELS = SCRIPT, ROOT, fit, (KNOWN, TOOLS)
    return z


@cache
def stage(panel):
    if panel == STOCK:
        k = isolated(previous.prior.previous)
        k.ROOT, k.ORDER, k.PANELS, k.fit = ROOT, fit.ORDER, (STOCK,), fit
        k.FRESH, k.fresh = STOCK, stock
        spec = k.spec
        k.spec = lambda arm: {**spec(arm), "extension": checksum(SCRIPT)}
        engine = k.stage()
        engine.CROSS, engine.cases = STOCK, stock
        return engine
    s = standard().stage(panel)
    cfg = s.config
    s.config = lambda name, arm: {
        **cfg(name, arm),
        "wrapper": checksum(previous.SCRIPT),
    }
    if panel == KNOWN:
        check = s.checked

        @cache
        def checked(p, arm, file=None):
            result = check(p, arm, file)
            if (
                arm in previous.fit.ORDER
                and result[:2] != previous.stage(p).checked(p, arm)[:2]
            ):
                raise ValueError("Earlier decisions or signals changed")
            return result

        s.checked = checked
    return s


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    if panel == STOCK:
        deps = [
            fit.READY,
            stock.READY,
            previous.control.runner.BUILD,
            previous.control.gain.READY,
        ]
        for arm in fit.ORDER:
            dest = marker(panel, arm)
            yield Work(
                "cutoff-stock-" + arm,
                dest,
                (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
                tuple(deps),
            )
            deps.append(dest)
    elif panel in (KNOWN, TOOLS):
        for j in standard().jobs(panel):
            yield replace(
                j,
                key="cutoff-" + panel + "-" + j.command[-1],
                requires=(*j.requires, previous.marker(KNOWN, fit.RESET)),
            )
    else:
        raise ValueError("Unknown cutoff comparison")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            stage(panel).sessions().run(arm)
        else:
            stage(panel).run(panel, arm)
