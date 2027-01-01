"""Generate complete evidence sessions after each change and test unaided collateral effects."""

import sys
from pathlib import Path

import dense_three_command_fit as fit
import dense_three_evidence_worker as worker
from dense_action_parent import isolated

SCRIPT = Path(__file__)
prior = fit.capture.probe
parent, logic = prior.tools, prior.study
cap = fit.cap
engine = isolated(parent)
engine.SCRIPT, engine.ROOT, engine.fit, engine.ORDER = (
    SCRIPT,
    fit.ROOT / "evidence",
    fit,
    fit.ORDER,
)
test = isolated(logic)
test.SCRIPT, test.ROOT, test.fit = SCRIPT, fit.ROOT / "independent", fit
COMPARE = (fit.BASE, fit.BOTH, fit.RESET)
REPLAY = logic.REPLAY


def unchanged(earlier, later):
    return earlier[:2] == later[:2] and earlier[4] == later[4]


def verify(c):
    fit.checked(c)
    z = engine.stage(c)
    z.checked(fit.RESET)
    if not unchanged(parent.stage(c).checked(fit.old.ROUTE), z.checked(fit.BASE)):
        raise ValueError("Unmodified evidence sessions changed")
    for a in fit.EDITS:
        z.checked(a)


def run(c, a):
    z = engine.stage(c)
    worker.guard(z)
    fit.checked(c)
    (engine.ROOT / c).mkdir(exist_ok=True, parents=True)
    with logic.physical.engine().active(c):
        z.run(a)
    if a == fit.BASE and not unchanged(
        parent.stage(c).checked(fit.old.ROUTE), z.checked(a)
    ):
        raise ValueError("Evidence baseline changed")
    if a == fit.RESET:
        verify(c)
    print("Verified full command histories", c, a, flush=True)


def verify_logic(c, p):
    fit.checked(c)
    z = test.stage(c, p)
    original = z.checked(p, fit.BASE)[:2]
    if (
        original != logic.stage(c, p).checked(p, fit.old.ROUTE)[:2]
        or original != z.checked(p, fit.RESET)[:2]
        or original[1] != z.checked(p, fit.BOTH)[1]
    ):
        raise ValueError("Unreproduced generation or comparison drift")


def independent(c, p):
    fit.checked(c)
    z = test.stage(c, p)
    with logic.physical.engine().active(c):
        for a in COMPARE:
            worker.prepare_student([SCRIPT.name])
            z.run(p, a)
    verify_logic(c, p)
    print("Verified baseline, refit and restoration", c, p, flush=True)


def jobs(c):
    from campaign import Work

    yield fit.job(c)
    deps = [
        fit.marker(c),
        parent.marker(c),
        prior.runner.native(prior.runner.TOOLS).BUILD,
    ]
    driver = cap.twin.job(cap.twin.CUTS[0]).command[:-2]
    for a in fit.ORDER:
        path = engine.stage(c).marker(a)
        yield Work(
            "commands-session-" + c + "-" + a,
            path,
            (*driver, SCRIPT.name, c, a),
            tuple(deps),
        )
        deps.append(path)
    for p in (REPLAY, *logic.prior.PANELS):
        deps.append(logic.marker(c, p))
        path = test.marker(c, p)
        yield Work(
            "commands-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key = sys.argv[1:]
        if key in logic.PANELS:
            independent(c, key)
        else:
            run(c, key)
