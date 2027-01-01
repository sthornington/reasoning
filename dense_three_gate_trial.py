"""Replay the independent three-factor tasks with position-sensitive weights."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_gate as g
import dense_three_trial as t
from binding_portable import checksum

SCRIPT = Path(__file__)


@cache
def stage():
    z = g.j.d.previous.isolate(t)
    z.w = g
    z.SCRIPT = SCRIPT
    config = z.config

    def bind(mode, name):
        return {**config(mode, name), "engine": checksum(t.SCRIPT)}

    z.config = bind
    return z


def jobs(mode):
    for job in stage().jobs(mode):
        yield replace(job, key=job.key.replace("three-channel-", "three-gate-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(*sys.argv[1:])
