"""Collect actual deployed gate, up and product coordinates on disjoint questions."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_offset_trace as capture
import dense_three_preference_trial as trial
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
MODEL = trial.fit.QUIET
PANEL = trial.NEW
ROOT = trial.fit.ROOT / "gate-replay"
KINDS = ("parcel", "inventory")


@cache
def indices(kind):
    if kind not in KINDS:
        raise ValueError("Unknown gate capture")
    part = [i for i, q in enumerate(trial.stage(PANEL).cases.questions()) if q.kind == kind]
    if len(part) != capture.N:
        raise ValueError("Missing questions")
    return part


@cache
def recorder(kind):
    part = indices(kind)
    s = trial.stage(PANEL)
    z = isolated(capture)
    path = ROOT / (kind + ".json")
    z.READY = path
    z.logic = SimpleNamespace(
        compact=SimpleNamespace(deployment=lambda: s.fit.deployment(MODEL)),
        fit=SimpleNamespace(path=s.gain.head),
        MODEL=MODEL,
    )

    def examples():
        seq = s.cases.checked()
        return {kind: [seq[i] for i in part]}

    z.data = SimpleNamespace(TRAIN=kind, checked=examples)

    def config():
        spec = s.spec(MODEL)
        return {
            "source": checksum(capture.SCRIPT),
            "driver": checksum(SCRIPT),
            "kind": kind,
            "native": capture.instrument().built(),
            "inputs": read(trial.fresh.READY)["digest"],
            "history": read(s.marker(PANEL, MODEL))["digest"],
            "model": spec,
        }

    z.config = config
    original = z.checked
    z.checked = lambda file=path: original(file)
    return z


def jobs():
    from campaign import Work

    for k in KINDS:
        yield Work(
            "gate-capture-" + k,
            ROOT / (k + ".json"),
            (*capture.t.j.c.d.job().command[:-2], SCRIPT.name, k),
            (capture.BUILD, trial.marker(PANEL, trial.fit.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        recorder(*sys.argv[1:]).run()
