"""Launch saved compact models independently on logic and evidence sessions."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gap_fresh as fresh
import dense_three_modes as fit
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
cut = fresh.cut
prior, tools = fresh.prior, fresh.repair.old
ROOT = fit.ROOT / "eval"
PANEL, TOOLS = "replication", "sessions"


def replacement():
    z = fresh.repair.replacement()
    z.FULL = z.CUT = fit.BASE
    z.SHORT = z.ORDER = fit.ORDER
    z.head = lambda a: cut.head(cut.FULL)
    z.deployment = fit.deployment
    z.READY = fit.READY
    return z


def seal():
    return {
        "driver": checksum(SCRIPT),
        "sorted": read(fit.READY)["digest"],
        "fit": checksum(fit.SCRIPT),
    }


@cache
def stage():
    z = isolated(prior.control)
    z.ROOT, z.ARMS, z.CROSS = ROOT, {PANEL: fit.ORDER}, PANEL
    z.fit = replacement()
    z.gain = SimpleNamespace(**vars(prior.control.gain))
    z.gain.BASE = fit.BASE
    z.gain.adapter = lambda a: a
    z.gain.head = z.fit.head
    z.requests = fresh.requests
    z.runner = prior.runner
    z.buffers = lambda p, a: prior.runner.memory(
        z.marker(p, a).with_suffix(".log").read_text(errors="replace")
    )

    def cfg(p, a):
        return {
            **seal(),
            "test": read(fresh.READY)["digest"],
            "panel": p,
            "arm": a,
            "original": {"model": fit.deployment(a)[1]},
            "head": cut.config()["gain"],
            "requests": digest(z.requests(p)),
            "native": prior.runner.instrument().built(),
            "control": checksum(prior.control.SCRIPT),
            "base": read(fresh.marker(fit.BASE))["digest"],
        }

    z.config = cfg
    return z


@cache
def evidence():
    z = isolated(tools)
    z.ROOT, z.ORDER, z.cut = ROOT / TOOLS, fit.ORDER, replacement()
    cfg = z.config
    z.config = lambda a: {**cfg(a), **seal(), "tool_driver": checksum(tools.SCRIPT)}
    return z


def marker(panel, arm):
    if panel == TOOLS:
        return evidence().marker(arm)
    return stage().marker(panel, arm)


def jobs(panel):
    from campaign import Work

    deps = [fit.READY, prior.runner.BUILD, fresh.marker(fit.RESET), fresh.DEST]
    if panel == TOOLS:
        deps.extend(
            (
                tools.BUILD,
                fresh.repair.marker(TOOLS, fit.RESET),
                marker(PANEL, fit.RESET),
            )
        )
    for arm in fit.ORDER:
        dest = marker(panel, arm)
        yield Work(
            "mode-" + panel + "-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        panel, arm = sys.argv[1:]
        if panel == TOOLS:
            (ROOT / TOOLS).mkdir(parents=True, exist_ok=True)
            evidence().stage(True).run(arm)
        else:
            stage().run(panel, arm)
