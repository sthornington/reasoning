"""Compare the identical diagonal channel selections in two additional layouts."""

import sys
from pathlib import Path

import dense_scale_sixteen_order as order
import dense_scale_sixteen_trial as original

SCRIPT = Path(__file__)
driver = order.iso(original)
d = driver.d = order.d
driver.SCRIPT = driver.controller.SCRIPT = driver.controller.controller.SCRIPT = SCRIPT
driver.controller.d = driver.controller.controller.d = d
t, j, c = driver.t, driver.j, driver.c
experiment, sealed = driver.experiment, driver.sealed


def jobs(mode):
    from campaign import Work

    control = list(original.jobs(mode))[-1].marker
    for item in driver.jobs(mode):
        if item.command[-3] != SCRIPT.name:
            raise ValueError("Different reader")
        yield Work(
            "active-groups-" + item.key.removeprefix("sixteen-"),
            item.marker,
            item.command,
            (*item.requires, control),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode, m = sys.argv[1:]
        if mode in (driver.TAG, t.LONG):
            sealed().run(m, t.LONG if mode == t.LONG else t.DIRECT)
        elif mode == driver.TOOLS:
            experiment().panel(mode).stage().t.tools(m)
        elif mode in (driver.FIRST, driver.SECOND):
            experiment().panel(mode).stage().run(m, t.DIRECT)
        else:
            raise ValueError("Unknown control")
