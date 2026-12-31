"""Replay Joint on the new operand panel before intervening inside the learned gate."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_operand_trial as probe
from binding_portable import checksum

fit = probe.fit
REPLAY = [i * 32 + i for i in range(12)]


def prompts():
    xs = [p for p, _ in probe.checked()]
    for x in xs + [xs[i] for i in REPLAY]:
        yield x, "-"


@cache
def study():
    module = fit.cap.parent.isolated(fit.cap)
    module.cases = SimpleNamespace(ROOT=probe.ROOT / "states", READY=probe.READY)
    module.N, module.REPLAY = probe.N + len(REPLAY), REPLAY
    module.requests = prompts
    for k in fit.FILES:
        stage = module.stage(k)

        def config(key, original=stage.config):
            cfg, files = original(key)
            return {
                **cfg,
                "operand": probe.cfg(),
                "study_roles": checksum(Path(__file__)),
            }, files

        stage.config = config
    return module


def checked(k):
    if k not in fit.FILES:
        raise ValueError("Wrong layout")
    doc = study().check(k)
    if doc["tokens"] != fit.cap.check(k)["tokens"]:
        raise ValueError("Different readout vocabulary")
    return doc


def jobs():
    from campaign import Work

    for k in fit.FILES:
        yield Work(
            "role-states-" + k,
            study().stage(k).marker(k),
            (*fit.cap.d.CMD[:-1], "dense_role_capture.py", k),
            (
                probe.READY,
                probe.stage().marker(k + "-" + fit.PRODUCT),
                fit.cap.stage(k).marker(k),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        k = sys.argv[1]
        study().stage(k).capture(k)
        checked(k)
        print("Repeated all role states", k, flush=True)
