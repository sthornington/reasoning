"""Test the stored edits with the cutoff fixed or the removed amount fixed."""

import sys
from functools import cache
from pathlib import Path

import dense_three_budget_trial as budget
import dense_three_donor_trial as driver
import dense_three_sum_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
cases = fit.cases
first = cases.first
ROOT = fit.ROOT / "eval"
KNOWN, CHANGED, STOCK, TOOLS = PANELS = ("limit", "removed", budget.STOCK, budget.TOOLS)
REVIEW = (fit.BASE, *fit.EDITS, fit.RESET)


def order(panel):
    if panel not in PANELS:
        raise ValueError("Unknown operand panel")
    return REVIEW if panel in (KNOWN, STOCK) else fit.ORDER


@cache
def stage(panel):
    z = isolated(driver)
    z.ROOT, z.ORDER, z.PANELS, z.fit = ROOT, order(panel), (panel,), fit
    if panel != TOOLS:
        z.FRESH = panel
        if panel == KNOWN:
            z.fresh = first.data.trial.stage(first.PANEL).cases
        elif panel == CHANGED:
            z.fresh = cases
        else:
            z.fresh = fit.base.teacher.stock
    spec = z.spec
    z.spec = lambda arm: {**spec(arm), "operand": checksum(SCRIPT)}
    s = z.stage()
    if panel != TOOLS:
        s.CROSS, s.cases = panel, z.fresh
        check = s.checked

        @cache
        def verified(p, arm, file=None):
            result = check(p, arm, file)
            if p == CHANGED:
                original = actual(KNOWN, arm)
                indices = first.data.indices("inventory")
                for i, q in enumerate(cases.questions()):
                    if q.limit == 1 and any(
                        x[i] != y[indices[i]]
                        for x, y in zip(result[:2], original[:2], strict=True)
                    ):
                        raise ValueError("Middle question did not reproduce")
            elif arm in (fit.BASE, fit.RESET):
                old = (
                    first.actual(arm) if p == KNOWN else budget.stage(p).checked(p, arm)
                )
                if result[:2] != old[:2]:
                    raise ValueError("Different reference")
            return result

        s.checked = verified
    return s


def actual(panel, arm):
    if panel == KNOWN and arm not in REVIEW:
        return first.actual(arm)
    if panel == STOCK and arm not in REVIEW:
        return budget.stage(panel).checked(panel, arm)
    return stage(panel).checked(panel, arm)


def marker(panel, arm):
    return stage(panel).marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, driver.control.runner.BUILD, driver.control.gain.READY]
    if panel == KNOWN:
        deps.append(first.marker(fit.RESET))
    elif panel == CHANGED:
        deps.extend((cases.READY, marker(KNOWN, fit.RESET)))
    elif panel == STOCK:
        deps.append(budget.marker(STOCK, fit.RESET))
    elif panel == TOOLS:
        deps.append(marker(CHANGED, fit.RESET))
    for arm in order(panel):
        p = marker(panel, arm)
        yield Work(
            "sum-" + panel + "-" + arm,
            p,
            (*fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(p)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            stage(panel).sessions().run(arm)
        else:
            stage(panel).run(panel, arm)
