"""Generate independent replies with a first-token projection and unchanged caches."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_crossed_trial as crossed
import dense_three_local_fit as fit
import dense_three_mode_cause as swap
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
runner, base = fit.runner, fit.base
ROOT = runner.ROOT / "trials"
REPLAY, CROSS, TOOLS = PANELS = (base.PANEL, crossed.PANEL, base.TOOLS)


def prior(panel, a):
    if panel == CROSS:
        return crossed.marker(a)
    return base.marker(panel, a)


def earlier(panel, a):
    if panel == CROSS:
        return crossed.stage().checked(panel, a)
    return base.stage().checked(panel, a)


def config(p, a):
    kind = runner.TOOLS if p == TOOLS else runner.LOGIC
    verified = fit.checked()
    sha = checksum(fit.head(a))
    if sha != verified["files"][fit.BASE if a == fit.RESET else a]:
        raise ValueError("Wrong local projection")
    return {
        "script": checksum(SCRIPT),
        "arm": a,
        "panel": p,
        "implementation": [
            checksum(m.SCRIPT)
            for m in (runner, fit, base, base.prior.control, base.tools)
        ],
        "native": runner.native(kind).built(),
        "original": {"model": fit.deployment(a)[1]},
        "head": sha,
        "weights": read(fit.READY)["digest"],
        "control": read(prior(p, base.fit.BASE))["digest"],
    }


@cache
def stage(panel):
    if panel not in (CROSS, REPLAY):
        raise ValueError("Unknown logic questions")
    z = isolated(base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT, {panel: fit.ORDER}, panel
    z.fit.deployment, z.fit.head = fit.deployment, fit.head
    z.gain.BASE, z.gain.head = fit.BASE, fit.head
    z.runner = runner.native(runner.LOGIC)
    z.requests = crossed.requests if panel == CROSS else base.fresh.requests
    z.buffers = lambda p, a: base.prior.runner.memory(
        z.marker(p, a).with_suffix(".log").read_text(errors="replace")
    )

    def cfg(p, a):
        seq = z.requests(p)
        if any(x[:2] != [0, 0] for x in seq):
            raise ValueError("External signal supplied")
        return {
            **config(p, a),
            "requests": digest(seq),
            "panel_id": read(crossed.cases.READY if p == CROSS else base.fresh.READY)[
                "digest"
            ],
        }

    z.config = cfg
    check = z.checked

    @cache
    def verified(p, a, file=None):
        got = check(p, a, file)
        if a == fit.BASE and got[:2] != earlier(p, base.fit.BASE)[:2]:
            raise ValueError("Measuring gates or values changed the baseline")
        return got

    z.checked = verified
    return z


@cache
def evidence():
    z = isolated(base.tools)
    z.ROOT, z.ORDER = ROOT / TOOLS, fit.ORDER
    z.cut = SimpleNamespace(
        FULL=fit.BASE,
        CUT=fit.BASE,
        RESET=fit.RESET,
        SHORT=fit.ORDER,
        head=fit.head,
        deployment=fit.deployment,
    )
    z.binary = lambda a: runner.native(TOOLS).EXE

    def cfg(a):
        doc = config(TOOLS, a)
        original = base.evidence().config(base.fit.BASE)
        return {
            **doc,
            "benchmark": original["benchmark"],
            "audit": original["audit"],
            "session": original["session"],
            "model": doc["original"]["model"],
            "exe": checksum(z.binary(a)),
        }

    z.config = cfg
    return z.stage(True)


def marker(p, a):
    return evidence().marker(a) if p == TOOLS else stage(p).marker(p, a)


def jobs(p):
    from campaign import Work

    deps = [
        fit.READY,
        runner.native(runner.LOGIC).BUILD,
        runner.native(TOOLS).BUILD,
        prior(p, base.fit.BASE),
    ]
    if p == REPLAY:
        deps.extend((base.fresh.DEST, swap.marker(swap.RESET)))
    elif p == CROSS:
        deps.extend(
            (crossed.cases.DEST, prior(p, base.fit.FULL), marker(REPLAY, fit.RESET))
        )
    elif p == TOOLS:
        deps.extend((prior(TOOLS, base.fit.RESET), marker(REPLAY, fit.RESET)))
    else:
        raise ValueError("Unknown panel")
    for a in fit.ORDER:
        path = marker(p, a)
        yield Work(
            "local-" + p + "-" + a,
            path,
            (*base.cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, p, a),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(exist_ok=True, parents=True)
            evidence().run(arm)
        else:
            stage(panel).run(panel, arm)
