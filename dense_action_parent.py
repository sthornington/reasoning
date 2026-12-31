"""Run the frozen compact training code on the wide control with isolated settings."""

import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import dense_action_broad as compact
import dense_budget_trial as base
from binding_portable import checksum

KEY = base.pack.WIDE
SCRIPT = "dense_action_parent.py"


def weights(k):
    if k != KEY:
        raise ValueError("Control must use wide weights")
    info, files = base.pack.verify(k)
    shape = {**info, "widths": [base.pack.p.FULL] * 26}
    if compact.f.ac.shape(shape) != (8448, 3244981248):
        raise ValueError("Changed parent")
    return shape, files


def isolated(original):
    # Each existing stage fingerprints its own Python source. Import that exact
    # file into a private namespace so the compact pipeline remains unchanged.
    spec = spec_from_file_location("_wide_" + original.__name__, original.__file__)
    stage = module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage


@lru_cache(maxsize=1)
def stages():
    cap = isolated(compact.f.ac)
    cap.FILES = (KEY,)
    cap.prior = SimpleNamespace(
        pack=SimpleNamespace(verify=weights, p=base.pack.p),
        t=base.t,
        marker=base.marker,
    )
    original = cap.config

    def configuration(k):
        cfg, files = original(k)
        ref = compact.f.ac.checked(compact.f.ac.FILES[0])
        if (
            cfg["inputs"]
            != cap.read(compact.f.ac.marker(compact.f.ac.FILES[0]))["config"]["inputs"]
            or len(ref["records"]) != cap.N
        ):
            raise ValueError("Unmatched training split")
        return {**cfg, "control": checksum(Path(__file__))}, files

    cap.config = configuration
    fit = isolated(compact.f)
    fit.ac = cap
    trial = isolated(compact.action)
    trial.f = fit
    panel = isolated(compact)
    panel.f = fit
    panel.action = trial
    return cap, fit, trial, panel


def check_labels():
    cap = stages()[0]
    x = cap.checked(KEY)
    y = compact.f.ac.checked(compact.f.ac.FILES[0])
    if x["tokens"] != y["tokens"] or [r[:4] for r in x["records"]] != [
        r[:4] for r in y["records"]
    ]:
        raise ValueError("Mismatched teacher targets")


def jobs():
    from campaign import Work

    cap, fit, tr, panel = stages()
    for s in cap.jobs():
        yield Work(
            s.key,
            s.marker,
            (*s.command[:-2], SCRIPT, "capture"),
            (*s.requires, compact.f.ac.marker(compact.f.ac.FILES[0])),
        )
    for s in fit.jobs():
        yield Work(s.key, s.marker, (*s.command[:-2], "--action-parent"), s.requires)
    for phase in base.t.PANELS:
        for s in tr.jobs(phase):
            yield Work(
                s.key,
                s.marker,
                (*s.command[:-4], SCRIPT, "test", *s.command[-2:]),
                s.requires,
            )
    for s in panel.jobs():
        yield Work(
            s.key,
            s.marker,
            (*s.command[:-3], SCRIPT, "broad", s.command[-1]),
            s.requires,
        )


def run(mode, *args):
    cap, fit, tr, panel = stages()
    if mode == "capture":
        cap.capture(KEY)
        return check_labels()
    if mode == "fit":
        check_labels()
        return fit.run(KEY)
    if mode == "test":
        return tr.run(KEY, *args)
    if mode == "broad":
        return panel.run(KEY, *args)
    raise ValueError("Unknown experiment")


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
