"""Replay the frozen transfer and tool comparisons on the separate paired readers."""

import sys
from pathlib import Path

import dense_scale_entry_trial as base
import dense_scale_path_balance as balance
import dense_scale_path_trial as old

SCRIPT = Path(__file__)
d, j = balance.d, balance.j
t, c, TAG, TOOLS = old.t, old.c, old.TAG, old.TOOLS
controller = j.d.previous.isolate(base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
sealed, experiment = controller.sealed, controller.experiment


def jobs(which):
    from campaign import Work

    if which not in (TAG, t.LONG, TOOLS):
        raise ValueError("Unknown split reader comparison")
    ref = (
        old.experiment().panel(TOOLS).marker(c.RESET, TOOLS)
        if which == TOOLS
        else old.sealed().marker(c.RESET, t.DIRECT if which == TAG else which)
    )
    for item in controller.jobs(which):
        if not item.key.startswith("entry-") or SCRIPT.name not in item.command:
            raise ValueError("Wrong transfer driver")
        yield Work(
            "split-reader-" + item.key[6:],
            item.marker,
            item.command,
            (*item.requires, balance.AUDIT, ref),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which, m = sys.argv[1:]
        if which in (TAG, t.LONG):
            sealed().run(m, t.LONG if which == t.LONG else t.DIRECT)
        elif which == TOOLS:
            experiment().panel(which).stage().t.tools(m)
        else:
            raise ValueError("Unknown comparison")
