"""Test decimal order with conflicting digits on fresh supplied observations."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_action_parent as parent
import dense_boundary_trial as boundary
import dense_place_cases as cases
from binding_portable import checksum
from width_study import read

base, action = parent.base, parent.compact.action
f, t = action.f, action.t
KEYS = (parent.KEY, "peak-23", "even-23")
ORIGINAL = "original"
RULES = (ORIGINAL, f.JOINT, f.SHUFFLE, f.OPEN, f.DIRECT, f.RESET)
TEACHER = boundary.TEACHER
SCRIPT = "dense_place_trial.py"
ARMS = {f"{k}-{arm}": (k, arm) for arm in RULES for k in KEYS}


def marker(name):
    if name not in ARMS and name != TEACHER:
        raise ValueError("Unknown model")
    return cases.ROOT / (name + ".json")


def runner(k):
    return parent.stages()[2] if k == parent.KEY else action


@lru_cache(maxsize=1)
def experiment():
    # Scope the new questions and artifact locations to a private evaluator.
    study = parent.isolated(boundary)
    study.cases = cases
    study.marker = marker
    study.ORDER = tuple(ARMS)
    original = study.setup

    def setup(name):
        if name == TEACHER:
            cfg, files = original(name)
        else:
            k, arm = ARMS[name]
            if arm == ORIGINAL:
                cfg, files = base.layout(k, t.BOUND)
            else:
                cfg, files = runner(k).layout(k, arm, t.BOUND)
            cfg.update(
                cases=cases.cfg(),
                tokens=read(cases.READY)["digest"],
                arm=name,
                budgets=[24],
                owner=f"{k}-{ORIGINAL}" if arm == f.RESET else name,
                parser=checksum(Path(boundary.n.d.e.task.__file__)),
            )
        return {
            **cfg,
            "evaluator": checksum(Path(boundary.__file__)),
            "place": checksum(Path(__file__)),
        }, files

    study.setup = setup
    return study


def jobs():
    from campaign import Work

    yield Work(
        "place-inputs",
        cases.READY,
        ("./torch-run", "dense_place_cases.py"),
        (cases.n.INPUTS,),
    )
    for name, (k, arm) in ARMS.items():
        needs = [cases.READY, boundary.e.BUILD]
        if arm == ORIGINAL:
            needs.append(base.marker(k, t.BOUND))
        else:
            needs.extend((runner(k).marker(k, arm, t.BOUND), marker(f"{k}-{ORIGINAL}")))
        if arm == f.RESET:
            needs.extend(marker(f"{k}-{a}") for a in RULES[1:-1])
        yield Work(
            "place-" + name, marker(name), (*t.d.CMD[:-1], SCRIPT, name), tuple(needs)
        )
    yield Work(
        "place-teacher",
        marker(TEACHER),
        (".local/research-tools/bin/python", "-u", SCRIPT, TEACHER),
        (cases.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        experiment().run(sys.argv[1])
