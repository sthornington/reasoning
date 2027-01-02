"""Validate reference deployments before opening the compact CPU model."""

from dataclasses import replace
from pathlib import Path

import dense_three_operand_host as h

SCRIPT = Path(__file__)


def recover(s):
    dest = h.marker(s)
    tmp = dest.with_suffix(".pending")
    if not dest.exists() and tmp.is_file():
        h.checked(s, tmp)
        tmp.replace(dest)
        h.checked(s)
        print("Recovered independently verified rows", s, flush=True)


def run():
    # Checking the reference recursively validates a second model. This must
    # happen outside the one-deployment-at-a-time context.
    h.c.study().checked(h.MODEL, h.c.RESET)
    for s in h.panel.ALL:
        recover(s)
    h.run()


def jobs():
    first, stage = h.jobs()
    yield first
    yield replace(stage, command=(*stage.command[:-2], SCRIPT.name))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
