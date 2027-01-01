"""Deploy refits trained on the compact network's own feature distribution."""

import sys
from functools import cache
from pathlib import Path

import dense_three_drift as fit
import dense_three_refold_trial as previous
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
prior = previous.prior


def marker(arm):
    if arm == fit.BASE:
        return previous.marker(arm)
    if arm not in fit.ORDER:
        raise ValueError("Unknown second pass")
    return fit.ROOT / (arm + ".json")


def checked(arm, file=None):
    if arm == fit.BASE:
        return previous.checked(arm)
    return stage().checked(arm, file)


@cache
def stage():
    runner = isolated(previous)
    runner.fit, runner.SCRIPT, runner.marker = fit, SCRIPT, marker
    config, verify = runner.config, runner.checked
    runner.config = lambda arm: {
        **config(arm),
        "parent_runner": checksum(previous.SCRIPT),
    }

    def replay(arm, file=None):
        if arm == fit.BASE:
            return previous.checked(arm)
        return verify(arm, file)

    runner.checked = replay
    return runner


def jobs():
    from campaign import Work

    deps = [fit.READY, previous.marker(fit.f.RESET), marker(fit.BASE)]
    for arm in fit.ORDER[1:]:
        yield Work(
            "drift-test-" + arm,
            marker(arm),
            (*prior.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().stage().run(sys.argv[1])
