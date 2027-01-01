"""Distill the teacher's relative evidence choices into three existing rows."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_domain_fit as baseline
import dense_three_domain_trial as original_trial
import dense_three_order_teacher as coach
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
panel = coach.panel
ROOT = panel.ROOT / "distill"
TEMP = 3.0
BASE, HARD, SOFT, SHAM, RESET = ORDER = (
    "original",
    "labels",
    "teacher",
    "displaced",
    "rollback",
)
EDITS = ORDER[1:-1]
study = isolated(baseline)
study.ROOT, study.SCRIPT = ROOT, SCRIPT
study.ORDER, study.EDITS = ORDER, EDITS
study.model.ORDER, study.model.EDITS, study.model.BOTH = ORDER, EDITS, SOFT
study.sessions.engine.ROOT, study.sessions.test.ROOT = (
    ROOT / "sessions",
    ROOT / "guards",
)
study.sessions.COMPARE, study.sessions.engine.ORDER = ORDER, ORDER
study.sessions.SCRIPT = study.sessions.engine.SCRIPT = study.sessions.test.SCRIPT = (
    SCRIPT
)
f = study.f
head, marker = study.head, study.marker
previous = study.config


def config(c):
    return {
        **previous(c),
        "protocol": checksum(baseline.SCRIPT),
        "training": read(coach.SOFT)["digest"],
        "calibration": read(panel.measurement.marker(c))["digest"],
        "temperature": TEMP,
    }


study.config = config
checked = study.checked


def targets(logprobs):
    import numpy as np

    if (
        logprobs.ndim != 2
        or logprobs.shape[1] != 4
        or len(logprobs) % 8
        or not np.isfinite(logprobs).all()
    ):
        raise ValueError("Unmatched training answers")
    action = np.column_stack(
        (logprobs[:, :2], np.logaddexp(logprobs[:, 2], logprobs[:, 3]))
    )
    exp = np.exp((action - action.max(axis=1, keepdims=True)) / TEMP)
    soft = exp / exp.sum(axis=1, keepdims=True)
    hard = np.eye(3)[np.tile([0, 0, 0, 0, 1, 1, 2, 2], len(soft) // 8)]
    return {HARD: hard, SOFT: soft, SHAM: soft[np.arange(len(soft)) ^ 4]}


def train(c):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    raw = panel.measurement.checked(c)
    x = np.fromfile(raw, dtype="<f4", count=panel.TRAIN * f.source.D).reshape(
        panel.TRAIN, -1
    )
    states = f.source.f.gate.normalize(x.astype(float))
    probabilities = np.array([q[2:] for q in coach.checked(True)])
    labels = targets(probabilities)
    expected = [
        min(2, f.source.TAGS.index(q["gold"].split()[0])) for q in coach.examples()
    ]
    if expected != labels[HARD].argmax(axis=1).tolist() or len(expected) != len(states):
        raise ValueError("Changed training actions")

    def learn(main, roles, calibration):
        if (
            len(main) != baseline.TRAIN
            or len(roles) != len(main)
            or len(calibration) != panel.data.TRAIN
        ):
            raise ValueError("Misaligned opening training")
        y = (roles[:, None] == np.arange(3)).astype(float)
        y -= y.mean(axis=1, keepdims=True)
        design = np.vstack((main, states))
        outcomes = np.vstack(
            (np.tile(y, (1, 3)), np.hstack([labels[a] - 1 / 3 for a in EDITS]))
        )
        gram = design @ design.T
        gram.flat[:: len(gram) + 1] += study.RIDGE
        solved = cho_solve(cho_factor(gram, overwrite_a=True), outcomes)
        weights = design.T @ solved
        if not np.isfinite(weights).all():
            raise ValueError("Invalid distillation")
        return dict(zip(EDITS, np.hsplit(weights, 3), strict=True))

    study.learn = learn
    study.fit(c)


PANEL = "order-crossover"
trial = isolated(original_trial)
trial.SCRIPT, trial.PANEL, trial.fit = SCRIPT, PANEL, study
trial.trial.SCRIPT, trial.trial.PANELS, trial.trial.ROOT, trial.trial.fit = (
    SCRIPT,
    (PANEL,),
    ROOT / "replies",
    study.model,
)


@cache
def inputs(p):
    if p != PANEL:
        raise ValueError("Unregistered panel")
    rows = original_trial.inputs(original_trial.PANEL) + panel.inputs()[panel.TRAIN :]
    if len(rows) != 2 * panel.data.HELD or any(
        len(a) != len(b)
        for a, b in zip(rows[: panel.data.HELD], rows[panel.data.HELD :], strict=True)
    ):
        raise ValueError("Wrong crossover")
    return rows


trial.inputs = trial.trial.inputs = inputs


def jobs(c):
    from campaign import Work

    yield Work(
        "record-orders-fit-" + c,
        marker(c),
        (
            "flock",
            ".local/readapt.lock",
            "./run-block-cut",
            "--record-order-fit",
            c,
            "fit",
        ),
        (panel.measurement.marker(c), coach.SOFT, baseline.marker(c)),
    )
    for j in trial.jobs(c):
        yield replace(
            j,
            key="record-orders-" + j.key,
            command=(*j.command[:-1], "replies", j.command[-1]),
        )
    for j in study.jobs(c):
        yield replace(j, key="record-orders-" + j.key)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key, *args = sys.argv[1:]
        if key == "fit":
            train(c)
        elif key == "replies":
            trial.run(c, *args)
        elif key in study.sessions.logic.PANELS:
            study.sessions.independent(c, key)
        else:
            study.sessions.run(c, key)
