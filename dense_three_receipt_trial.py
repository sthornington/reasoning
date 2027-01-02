"""Reload each learned date locator and run autonomous tools and unaided checks."""

import sys
from pathlib import Path

import dense_three_receipt_fit as fit
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student

h, C = fit.h, fit.C
prior = h.parent
SCRIPT = Path(__file__)
TOOLS, LOGIC = PANELS = prior.PANELS
ORDER = fit.ORDER
stage = isolated(h.s.pair)
stage.SCRIPT, stage.ROOT, stage.w = SCRIPT, fit.ROOT / "native", fit
stage.PANELS, stage.PRIMARY, stage.CHECKS = PANELS, ORDER, ORDER
marker = stage.marker


def verify(p, a):
    fit.checked()
    current = stage.stage(p).config(*stage.args(p, a))
    before = prior.stage.stage(p).config(*prior.stage.args(p, h.A))
    keys = (
        ("native", "model", "benchmark", "audit", "session", "exe")
        if p == TOOLS
        else ("native", "original", "panel", "source", "inputs")
    )
    if (
        current["arm"] != a
        or current["head"] != checksum(fit.head(C, a))
        or (current["head"] == before["head"]) != (a in (fit.BASE, fit.RESET))
        or any(current[k] != before[k] for k in keys)
    ):
        raise ValueError("Changed reader or tool environment")


def checked(p, a):
    verify(p, a)
    output = stage.stage(p).checked(*stage.args(p, a))
    if a in (fit.BASE, fit.RESET):
        previous = prior.checked(p, h.A)
        if output[:2] != previous[:2] or (
            p == TOOLS and not h.s.pair.m.old.sessions.unchanged(previous, output)
        ):
            raise ValueError("History changed outside the locator or after restoration")
    return output


def run(p, a):
    verify(p, a)
    z = stage.stage(p)
    if p == TOOLS:
        stage.support().worker.guard(z)
    marker(p, a).parent.mkdir(parents=True, exist_ok=True)
    with h.s.w.fit.cap.runner().active(C):
        prepare_student([SCRIPT.name])
        z.run(*stage.args(p, a))
        checked(p, a)
    print("Verified receipt treatment", p, a, flush=True)


def jobs(p):
    from campaign import Work

    driver = next(prior.jobs(p)).command[:-3]
    deps = [fit.READY, prior.marker(p, h.A)]
    for a in ORDER:
        dest = marker(p, a)
        yield Work(
            "catalog-contact-" + p + "-" + a,
            dest,
            (*driver, SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
