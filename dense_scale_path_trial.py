"""Run independent decisions and the fixed work diagnostic on the same five files."""

import sys
from pathlib import Path

import dense_scale_entry_next as n
import dense_scale_entry_trial as base
import dense_scale_path_fit as d
from binding_portable import checksum

SCRIPT = Path(__file__)
t, j, c = base.t, base.j, base.c
controller = j.d.previous.isolate(base)
controller.d = controller.controller.d = d
controller.SCRIPT = controller.controller.SCRIPT = SCRIPT
sealed, experiment = controller.sealed, controller.experiment
TAG = base.replay.TAG
TOOLS = base.previous.prior.TOOLS
CHECK = "choices"
probe = j.d.previous.isolate(n)
probe.SCRIPT = SCRIPT
probe.READY = d.ROOT / "choices.json"
probe.d = d
probe.ORDER = (probe.e.PARENT, probe.e.FIT, *d.ARMS)
probe.TITLE = "**How far do the later-state edits follow the original work?**"
original = probe.config
_verify_choices = probe.checked


def config():
    return {**original(), "check": checksum(n.SCRIPT), "trial": checksum(base.SCRIPT)}


def verify_choices(file=None):
    return _verify_choices(file or probe.READY)


probe.checked = verify_choices
probe.config = config


def jobs(which):
    from campaign import Work

    if which == CHECK:
        yield Work(
            "path-choices",
            probe.READY,
            (*j.c.d.job().command[:-2], SCRIPT.name, which),
            (d.READY, n.READY, sealed().marker(c.RESET)),
        )
        return
    if which not in (TAG, t.LONG, TOOLS):
        raise ValueError("Unknown path comparison")
    for item in controller.jobs(which):
        if not item.key.startswith("entry-") or SCRIPT.name not in item.command:
            raise ValueError("Wrong trial driver")
        yield Work("path-" + item.key[6:], item.marker, item.command, item.requires)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        which = sys.argv[1]
        if which == CHECK:
            probe.run()
        elif which in (TAG, t.LONG):
            sealed().run(sys.argv[2], t.LONG if which == t.LONG else t.DIRECT)
        elif which == TOOLS:
            experiment().panel(which).stage().t.tools(sys.argv[2])
        else:
            raise ValueError("Unknown path suite")
