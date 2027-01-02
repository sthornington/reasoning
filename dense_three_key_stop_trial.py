"""Free generation and rollback after a paired change in command weights."""

import sys
from pathlib import Path

import dense_three_key_stop_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student

s = fit.s
prior = s.pair
SCRIPT = Path(__file__)
TOOLS, LOGIC = PANELS = (prior.TOOLS, prior.t.LOGIC[0])
ORDER = fit.ORDER
stage = isolated(prior)
stage.SCRIPT, stage.ROOT, stage.w = SCRIPT, fit.ROOT / "native", fit
stage.PANELS, stage.PRIMARY, stage.CHECKS = PANELS, ORDER, ORDER
marker = stage.marker


def verify(p, a):
    fit.checked()
    current = stage.stage(p).config(*stage.args(p, a))
    initial = prior.stage(p).config(*prior.args(p, s.w.FULL))
    keys = (
        ("native", "model", "benchmark", "audit", "session", "exe")
        if p == TOOLS
        else ("native", "original", "panel", "source", "inputs")
    )
    if (
        current["arm"] != a
        or current["head"] != checksum(fit.head(fit.C, a))
        or (current["head"] == initial["head"]) != (a in (fit.BASE, fit.RESET))
        or any(current[k] != initial[k] for k in keys)
    ):
        raise ValueError("Changed model, head, inputs or runtime")


def checked(p, a):
    verify(p, a)
    output = stage.stage(p).checked(*stage.args(p, a))
    if a in (fit.BASE, fit.RESET):
        previous = prior.checked(p, s.w.FULL)
        if output[:2] != previous[:2] or (
            p == TOOLS and not prior.m.old.sessions.unchanged(previous, output)
        ):
            raise ValueError("Original replies or rollback drifted")
    elif p == LOGIC and output[1] != stage.stage(p).checked(p, fit.BASE)[1]:
        raise ValueError("Earlier comparison signal changed")
    return output


def run(p, a):
    verify(p, a)
    z = stage.stage(p)
    if p == TOOLS:
        stage.support().worker.guard(z)
    marker(p, a).parent.mkdir(parents=True, exist_ok=True)
    with s.w.fit.cap.runner().active(fit.C):
        prepare_student([SCRIPT.name])
        z.run(*stage.args(p, a))
        checked(p, a)
    print("Verified command contrast", p, a, flush=True)


def jobs(p):
    from campaign import Work

    driver = next(prior.jobs(p)).command[:-3]
    deps = [fit.READY, prior.marker(p, s.w.FULL)]
    for a in ORDER:
        dest = marker(p, a)
        yield Work(
            "catalog-repair-" + p + "-" + a,
            dest,
            (*driver, SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
