"""Record full residual trajectories on matched two-factor questions and action guards."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_minimax_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, c, j, d = trial.t, trial.c, trial.j, trial.d
s, r, f = t.s, t.r, d.f
SCRIPT = Path(__file__)
ROOT = d.ROOT / "factors"
PANEL = ("train", *trial.PRIMARY)
FILES = ("residual7", "joint7", "residual14", "joint14")
ORDER = (c.BASE, *FILES, c.RESET)
TOTAL = 1440


@cache
def questions(name):
    if name == "train":
        return s.study()[s.TRAIN]
    if name == trial.TAG:
        return t.panel().study()[s.TEST]
    if name == trial.OTHER:
        return trial.prior.second.other.distinct()
    raise ValueError("Unknown comparison")


@cache
def inputs():
    data = {
        "train": r.origin.inputs()[s.TRAIN],
        trial.TAG: t.student().inputs()[s.TEST],
        trial.OTHER: trial.prior.second.other.study().student().inputs()[s.TEST],
        "guards": [seq for seq, _ in f.steps.d.checked()[: f.HISTORY]],
    }
    ids = [seq for rows in data.values() for seq in rows]
    if (
        [len(v) for v in data.values()] != [288, 384, 384, 384]
        or len(set(map(tuple, ids))) != TOTAL
        or max(map(len, ids)) > 512
    ):
        raise ValueError("Unmatched input set")
    for name in PANEL:
        if len(data[name]) != len(questions(name)):
            raise ValueError("Incomplete question panel")
    return data


def deployment(m):
    if m in (c.BASE, c.RESET):
        return t.deployment(t.REF)
    if m in d.study.REFS:
        return d.previous.deployment(m)
    return d.deployment(m)


def config(m):
    return {
        "driver": checksum(SCRIPT),
        "tap": checksum(r.SCRIPT),
        "native": c.trace.built(),
        "file": deployment(m)[1],
        "mode": m,
        "prompts": digest(inputs()),
        "tasks": digest([questions(k) for k in PANEL]),
        "program": read(d.READY)["digest"],
        "baseline": read(d.previous.READY)["digest"],
        "direct": [
            read(trial.stage(k).marker(c.RESET))["digest"] for k in trial.PRIMARY
        ],
    }


@cache
def stage():
    z = j.d.previous.isolate(r)
    z.ROOT = ROOT
    z.ORDER = ORDER
    z.MODES = FILES
    z.TOTAL = TOTAL
    z.REPEATS = tuple(range(0, TOTAL, 48))
    z.SPLITS = (*PANEL, "guards")
    z.origin = SimpleNamespace(inputs=inputs)
    z.deployment = deployment
    z.config = config
    return z


def jobs():
    from campaign import Work

    deps = [
        c.trace.BUILD,
        d.READY,
        d.previous.READY,
        f.steps.d.READY,
        *(trial.stage(k).marker(c.RESET) for k in trial.PRIMARY),
    ]
    for m in ORDER:
        marker = stage().marker(m)
        yield Work(
            "factor-states-" + m,
            marker,
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(sys.argv[1])
