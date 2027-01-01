"""Measure generated token competition again after the correction, on the same states."""

import sys
from functools import cache
from pathlib import Path

import dense_three_key_lock as lock
import dense_three_prefix_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
fit = trial.fit


@cache
def study():
    z = isolated(lock)
    z.ROOT = fit.ROOT / "locked"
    z.key, z.fit, z.ORDER = trial.stage(), fit, fit.EDITS
    z.build_stage = lock.build_stage
    previous = z.config
    z.config = lambda arm: {**previous(arm), "extension": checksum(SCRIPT)}
    return z


def jobs():
    from campaign import Work

    z = study()
    for arm in z.ORDER:
        yield Work(
            "selector-prefix-lock-" + arm,
            z.marker(arm),
            (*z.key.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            (
                lock.BUILD,
                z.key.sessions().marker(fit.RESET),
                lock.marker(fit.PARENTS[arm]),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        z = study()
        z.ROOT.mkdir(parents=True, exist_ok=True)
        z.stage(sys.argv[1]).run(z.PANEL)
