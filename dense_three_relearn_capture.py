"""Measure activation drift on training prompts in the actual byte-matched files."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_prompt_trial as trial
import dense_three_sketch_capture as original
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
fit = trial.fit
ROOT = fit.ROOT / "relearn"
ref = original.earlier
data = original.data
source = trial.plan.stats.states
BASE = fit.BASE
CUTS = ("spared26", "history26", "spared53")
ORDER = (BASE, *CUTS)
N = ref.N + 96


def marker(a):
    if a not in ORDER:
        raise ValueError("Unregistered source")
    return ROOT / (a + ".json")


@cache
def inputs():
    train = data.checked()[data.TRAIN]
    commands = source.inputs()[192:]
    if len(commands) != 96 or any(x[:2] != [0, 0] for x in commands):
        raise ValueError("Changed command selection")
    seq = [*train, *(x[2:] for x in commands)]
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or not all(4 < len(x) < 488 for x in seq)
    ):
        raise ValueError("Unexpected calibration set")
    return seq


def head():
    return original.local.cut.head(original.local.cut.FULL)


def config(a):
    return {
        "script": checksum(SCRIPT),
        "layout": checksum(ref.SCRIPT),
        "loader": checksum(trial.SCRIPT),
        "writer": checksum(fit.pack.SCRIPT),
        "inputs": digest(inputs()),
        "native": original.stage().instrument().built(),
        "reference": read(original.READY)["digest"],
        "manifest": read(fit.READY)["digest"],
        "arm": a,
        "model": {"file": fit.checked()["files"][a], "head": checksum(head())},
    }


@cache
def stage(a):
    z = isolated(ref)
    z.ROOT, z.READY, z.EXE, z.SCRIPT = ROOT, marker(a), original.EXE, SCRIPT
    z.N = N
    z.REPEATS = z.t.b.d.source.repeats(N)
    z.data = SimpleNamespace(TRAIN=data.TRAIN, checked=lambda: {data.TRAIN: inputs()})
    z.config = lambda: config(a)
    z.logic = SimpleNamespace(
        compact=SimpleNamespace(deployment=lambda: trial.trial.deployment(a)),
        MODEL=a,
        fit=SimpleNamespace(path=lambda arm: head()),
    )
    check = z.checked

    def verified(file=z.READY):
        path = check(file)
        if a == BASE:
            prev = original.stage().checked()
            size = ref.STRIDE * ref.N
            with prev.open("rb") as old, path.open("rb") as new:
                if old.read(size) != new.read(size):
                    raise ValueError("Original calibration failed to replicate")
        return path

    z.checked = verified
    return z


def jobs():
    from campaign import Work

    deps = [original.READY, fit.READY, source.READY, original.BUILD]
    for a in ORDER:
        yield Work(
            "relearn-capture-" + a,
            marker(a),
            (*ref.t.j.c.d.job().command[:-2], SCRIPT.name, a),
            tuple(deps),
        )
        deps.append(marker(a))


def run(a):
    ROOT.mkdir(exist_ok=True, parents=True)
    if not marker(a).is_file():
        with trial.trial.active(a):
            stage(a).run()
    stage(a).checked()
    print("Reopened", a, ref.N, N - ref.N, flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        run(arm)
