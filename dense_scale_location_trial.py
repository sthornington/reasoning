"""Measure physical position fits with the original direct generation and tools."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_location_pack as d
import dense_switch_quiet_trial as prior
from binding_portable import checksum

SCRIPT = Path(__file__)
MODES = prior.MODES


@cache
def experiment():
    z = d.j.d.previous.isolate(prior)
    z.h = SimpleNamespace(
        ROOT=d.ROOT, READY=d.READY, MODES=("full", *d.ARMS), deployment=d.deployment
    )
    z.FILES = (*d.ARMS, d.c.RESET)
    z.SCRIPT = SCRIPT
    original = z.panel

    @cache
    def panel(which):
        b = original(which)
        if which != z.TOOLS:
            old = b.stamp

            def stamp():
                return {**old(), "controller": checksum(prior.SCRIPT)}

            b.stamp = stamp
        return b

    z.panel = panel
    return z


def jobs(which):
    from campaign import Work

    for a in experiment().jobs(which):
        yield Work(
            a.key.replace("forms-quiet", "locations"),
            a.marker,
            a.command,
            (*a.requires, d.u.TEST),
        )


def prepare():
    from campaign import Work

    u = d.u
    z = u.z
    for split in z.SPLITS:
        deps = [d.d.READY, u.f.steps.d.READY, u.r.origin.marker(u.r.t.WIDE)]
        if split == z.HELD:
            deps.append(z.marker(z.FIT))
        yield Work(
            "locations-cpu-" + split,
            z.marker(split),
            (
                "flock",
                ".local/action-fit.lock",
                "nice",
                "-n",
                "7",
                "python3",
                "-B",
                "-u",
                z.SCRIPT.name,
                split,
            ),
            tuple(deps),
        )
    for held in (False, True):
        mode = "held" if held else "fit"
        deps = (u.READY, z.marker(z.HELD)) if held else (u.f.READY, z.marker(z.FIT))
        yield Work(
            "locations-" + mode,
            u.TEST if held else u.READY,
            (
                "flock",
                ".local/budget-gram.lock",
                "./run-block-cut",
                "--scale-location-fit",
                mode,
            ),
            deps,
        )
    yield Work(
        "locations-export",
        d.READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--scale-location-pack",
        ),
        (u.READY, d.d.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        trial = experiment().panel(which).stage()
        if which == prior.TOOLS:
            trial.t.tools(m)
        else:
            trial.run(m, prior.v.SHORT)
