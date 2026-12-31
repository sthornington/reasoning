"""Capture matched final features separately from complete, unconstrained answers."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import dense_parcel_check as prior
import dense_selector_cases as cases
from binding_portable import checksum
from route_revision import report_identifiers
from width_study import read

cap, t = prior.fit.cap, prior.t
FILES = (cap.WIDE, cap.GUIDED, cap.PEAK)
SCRIPT = "dense_selector_trial.py"
JOINT, TEACHER = prior.JOINT, prior.TEACHER
REPLAY = [i * 32 + i for i in range(24)]


def requests():
    data = [p for p, _ in cases.checked()]
    for p in data + [data[i] for i in REPLAY]:
        yield p, "-"


@lru_cache(maxsize=1)
def capture():
    study = cap.parent.isolated(cap)
    study.N = cases.N + len(REPLAY)
    study.REPLAY = REPLAY
    study.requests = requests
    study.cases = SimpleNamespace(ROOT=cases.ROOT, READY=cases.READY)
    for k in FILES:
        station = study.stage(k)
        station.config = versioned(station.config)
    return study


def versioned(original):
    def config(k):
        cfg, paths = original(k)
        return {**cfg, "station": checksum(Path(__file__)), "panel": cases.cfg()}, paths

    return config


@lru_cache(maxsize=1)
def stage():
    study = cap.parent.isolated(prior.prior.source)
    study.cases = cases
    study.SCRIPT = SCRIPT
    study.ORIGINAL = JOINT
    study.base = prior.stage().base
    study.ARMS = {k + "-" + JOINT: (k, JOINT) for k in FILES}
    study.RULES = (JOINT,)
    study.f = prior.fit
    return study


def jobs():
    from campaign import Work

    yield Work(
        "selector-inputs",
        cases.READY,
        ("./torch-run", "dense_selector_cases.py"),
        (cases.training.READY,),
    )
    for k in FILES:
        yield Work(
            "selector-features-" + k,
            capture().stage(k).marker(k),
            (*t.d.CMD[:-1], SCRIPT, "features", k),
            (cases.READY, cap.stage(k).marker(k)),
        )
    for w in stage().jobs():
        if w.marker == cases.READY:
            continue
        yield Work(
            w.key.replace("place-", "selector-answer-", 1),
            w.marker,
            w.command,
            w.requires,
        )


def capture_record(k):
    study = capture()
    data = study.check(k)
    if data["tokens"] != cap.check(k)["tokens"]:
        raise ValueError("Changed vocabulary")
    return data, read(study.stage(k).marker(k))["config"]["width"]


if __name__ == "__main__":
    with report_identifiers():
        if len(sys.argv) == 3 and sys.argv[1] == "features":
            name = sys.argv[2]
            capture().stage(name).capture(name)
            capture_record(name)
            print("Repeated all station checks", name, flush=True)
        else:
            stage().experiment().run(sys.argv[1])
