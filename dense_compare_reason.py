"""Reuse the sealed two-order reasoning and play protocol with actual gain files."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_channel_trial as previous
import dense_compare_trial as t
from binding_portable import checksum
from width_study import read

c = t.c
d = t.j.d
SCRIPT = Path(__file__)
ORDER = ("transfer", "center", "self", "direct")


def key(w, m):
    if w != c.W or m not in ORDER:
        raise ValueError("Invalid comparison export")
    return w + "-" + m


def identity(w, m):
    return {
        **c.identity(m),
        "label": key(w, m),
        "driver_gain": checksum(SCRIPT),
        "protocol": checksum(previous.SCRIPT),
        "exports": read(c.READY)["digest"],
        "exploratory": True,
    }


def label(w, m):
    if w != c.W:
        raise ValueError("Not the compact student")
    return c.RESET if m == previous.RELOAD else m


@cache
def stage():
    trial = d.previous.isolate(previous)
    trial.a = SimpleNamespace(
        ROOT=t.ROOT, key=key, files=lambda w, m: t.deployment(m)[2]
    )
    trial.EDITS = trial.BROAD = ORDER
    trial.identities = identity
    trial.tool_marker = lambda w, m: t.marker(label(w, m), t.TOOLS)
    trial.tool_checked = lambda w, m: t.tool_checked(label(w, m))[0]
    return trial


def jobs():
    from campaign import Work

    for m in ORDER:
        deps = [
            c.READY,
            t.marker(c.RESET, t.TOOLS),
            t.marker(m, t.TOOLS),
            d.TEACHER,
            d.SEAL,
            d.INPUTS,
            d.f.p.READY,
        ]
        deps.extend(t.t.prior.stage().marker(w, t.t.u.PACK) for w in t.j.WIDTHS)
        yield Work(
            "compare-reason-" + m,
            stage().marker(c.W, m),
            (*t.j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().runner().run(c.W, sys.argv[1])
