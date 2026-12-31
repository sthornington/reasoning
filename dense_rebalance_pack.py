"""Physically remove the measured gate, up, down and adapter slices together."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_action_parent as parent
import dense_rebalance as study
from binding_portable import checksum
from width_study import read

original = study.base.pack
plan = study.plan
SCRIPT = "dense_rebalance_pack.py"


def keys(budget):
    if budget not in plan.BUDGETS:
        raise ValueError("No width experiment")
    return tuple(f"{a}-{budget}" for a in plan.EXPORT)


def allocations(budget):
    selected = study.checked(budget, study.FIT)["plan"]["widths"]
    # The validation scores never enter the choice of a channel or layer.
    profiles = plan.profiles()
    result = {
        key: plan.physical(budget, selected[arm], profiles)
        for key, arm in zip(keys(budget), plan.EXPORT, strict=True)
    }
    if any(
        info["shape"]["parameters"]
        != plan.a.checked()[f"even-{budget}"]["shape"]["parameters"]
        for info in result.values()
    ):
        raise ValueError("Unmatched physical budgets")
    return result


@lru_cache(maxsize=2)
def pack(budget):
    names = keys(budget)
    p = parent.isolated(original)
    p.ROOT = study.native.ROOT / str(budget) / "deploy"
    p.DONE = p.ROOT / "files.json"
    p.KEYS = names
    p.ARMS = (p.WIDE, *names, p.RESTORE)
    p.alloc = SimpleNamespace(
        checked=lambda: allocations(budget), SIZE=plan.a.SIZE, g=plan.a.g
    )

    def cfg():
        return {
            **original.cfg(),
            "choice": read(study.marker(budget, study.FIT))["digest"],
            "width": budget,
            "writer": checksum(Path(__file__)),
            "export": checksum(Path(original.__file__)),
        }

    p.cfg = cfg
    return p


def job(budget):
    from campaign import Work

    return Work(
        f"rebalance-pack-{budget}",
        pack(budget).DONE,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--rebalance",
            str(budget),
        ),
        (original.DONE, study.marker(budget, study.CHECK)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        pack(int(sys.argv[1])).build()
