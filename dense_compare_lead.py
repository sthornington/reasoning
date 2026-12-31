"""Separate the verdict margin from the decision to answer or request more evidence."""

import math
import sys
from functools import cache
from pathlib import Path
from statistics import mean

import dense_compare_cuts as q
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
CUT = "guided-23"
MODES = ("lift", "local", "donor", "reverse")
N = q.first.s.N
ROOT = q.ROOT / "lead"


def offset(rows, delta):
    if len(rows) != N or len(delta) != N or any(len(v) != 4 for v in (*rows, *delta)):
        raise ValueError("Expected training rows and four action scores")

    def gap(x):
        return max(x[:2]) - max(x[2:])

    v = mean(
        gap(x) - gap([a + b for a, b in zip(x, d, strict=True)])
        for x, d in zip(rows, delta, strict=True)
    )
    if not math.isfinite(v):
        raise ValueError("Invalid lead")
    return v


def shift():
    previous = q.stage(CUT)
    c = previous.c
    rows = [z[4:8] for z in c.checked(q.BASE)["rows"][:N]]
    effects = previous.fit.checked()["effect"]["transfer"][:N]
    return offset(rows, effects)


def targets(keys, y, wide):
    goals = q.first.fit.targets(keys, y, wide)
    return {
        "lift": y,
        "local": goals["self"],
        "donor": goals["transfer"],
        "reverse": -goals["transfer"],
    }


def design(y, goal, extra, guards):
    import numpy as np

    if len(y) != N or len(goal) != N or guards != q.first.s.GUARDS:
        raise ValueError("Wrong training samples")
    b = np.zeros((N + guards, 4))
    b[:N, 0] = extra + (goal - y) * 0.5
    b[:N, 1] = extra - (goal - y) * 0.5
    return b


def fit(x, heads, keys, y, wide):

    if len(x) != N + q.first.s.GUARDS or heads.shape != (4, x.shape[1]):
        raise ValueError("Wrong input shape")
    z = shift()
    print("Training correction", z, flush=True)
    a = (x[:, None, :] * heads[None, :, :]).reshape(-1, x.shape[1])
    return {
        m: q.first.fit.solve(a, design(y, goal, z, len(x) - N).reshape(-1))
        for m, goal in targets(keys, y, wide).items()
    }


@cache
def experiment():
    # Use the same numerical code in a private module with distinct artifact roots.
    variant = q.j.d.previous.isolate(q)
    variant.CUTS = (CUT,)
    variant.ROOT = ROOT
    variant.SCRIPT = SCRIPT
    variant.STEPS = (q.BASE, *MODES, q.first.c.RESET)
    trial = variant.stage(CUT)
    trial.c.MODES = MODES
    solver = trial.fit
    solver.targets = targets
    solver.fit = fit
    frozen = solver.config
    solver.config = lambda: {
        **frozen(),
        "inputs": read(q.stage(CUT).c.READY)["digest"],
        "replica": checksum(q.SCRIPT),
    }
    return variant


def jobs():
    from campaign import Work

    v = experiment()
    old = q.stage(CUT)
    for task in v.jobs():
        command = tuple(
            "--compare-lead" if k == "--compare-cuts" else k for k in task.command
        )
        yield Work(
            task.key.replace("compare-cut-", "compare-lead-"),
            task.marker,
            command,
            (*task.requires, old.marker(old.c.RESET, old.TOOLS)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k, task, m = sys.argv[1:]
        t = experiment().stage(k)
        if task == "fit":
            if t.c.checked(q.BASE)["hash"] != q.stage(k).c.checked(q.BASE)["hash"]:
                raise ValueError("Changed starting states")
            t.fit.run()
        else:
            {"trace": t.c.run, t.HELD: t.run, t.TOOLS: t.tools}[task](m)
