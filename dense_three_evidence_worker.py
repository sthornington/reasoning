"""Make free pages before each short-lived CUDA process, including later tool turns."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_alphabet_tools as tools
from memory_watch import prepare_student


def jobs(c):
    for job in tools.jobs(c):
        if job.command[-3] != tools.SCRIPT.name:
            raise ValueError("Unrecognized session launcher")
        yield replace(
            job, command=(*job.command[:-3], Path(__file__).name, c, job.command[-1])
        )


def guard(session):
    class Guarded(session.Engine):
        def generate(self, requests, limit):
            prepare_student([tools.SCRIPT.name])
            return super().generate(requests, limit)

    session.Engine = Guarded


def run(c, a):
    session = tools.stage(c)
    if session.run.__globals__ is not vars(session):
        raise ValueError("Expected isolated session")
    guard(session)
    tools.run(c, a)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
