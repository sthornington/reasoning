"""Fresh numerical controls sealed after saving the four-row treatments."""

import sys
from functools import cache
from pathlib import Path

import dense_three_preference_fit as fit
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = fit.ROOT / "unseen"
READY, DEST = ROOT / "inputs.json", ROOT / "teacher.json"
prior = fit.replay.prior.fresh
SEED = 99137218
NAMES = dict(zip("AMUWYZ", "LNPQSX", strict=True))


@cache
def setup():
    z = isolated(prior)
    z.ROOT, z.SCRIPT, z.READY, z.DEST = ROOT, SCRIPT, READY, DEST
    z.PREVIOUS = (*prior.PREVIOUS, prior.READY)
    z.fit, z.SEED, z.NAMES = fit, SEED, NAMES
    p = z.panel()
    check = p.checked

    @cache
    def checked(file=READY):
        seq = check(file)
        if set(map(tuple, seq)).intersection(map(tuple, prior.panel().checked())):
            raise ValueError("Reused a previously measured input")
        return seq

    p.checked = checked
    return z


def panel():
    return setup().panel()


def reference():
    return setup().reference()


def job():
    from campaign import Work

    return Work(
        "name-value-cases",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--name-value-cases"),
        (fit.READY, prior.READY, *prior.PREVIOUS),
    )


def reference_job():
    from campaign import Work

    return Work(
        "name-value-teacher",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "reference"),
        (READY, prior.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["reference"]:
            reference().run()
        elif not sys.argv[1:]:
            panel().prepare()
        else:
            raise ValueError("Unknown validation operation")
