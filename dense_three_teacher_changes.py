"""Transfer within-question changes in teacher action scores instead of offsets."""

import sys
from dataclasses import replace
from pathlib import Path

import dense_three_order_distill as old
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = old.ROOT / "changes"
s = isolated(old)
fit = s.study
trial = s.trial
BASE, CENTER, SCALE, REVERSE, RESET = ORDER = (
    "original",
    "center",
    "scaled",
    "opposite",
    "rollback",
)
EDITS = ORDER[1:-1]
s.ROOT = fit.ROOT = ROOT
s.SCRIPT = fit.SCRIPT = trial.SCRIPT = trial.trial.SCRIPT = SCRIPT
fit.sessions.SCRIPT = fit.sessions.test.SCRIPT = fit.sessions.engine.SCRIPT = SCRIPT
fit.sessions.engine.ROOT, fit.sessions.test.ROOT, trial.trial.ROOT = (
    ROOT / "sessions",
    ROOT / "guards",
    ROOT / "replies",
)
s.ORDER = fit.ORDER = fit.model.ORDER = fit.sessions.COMPARE = (
    fit.sessions.engine.ORDER
) = ORDER
s.EDITS = fit.EDITS = fit.model.EDITS = EDITS
fit.model.BOTH = SCALE
prior = s.config


def config(c):
    return {**prior(c), "distillation": checksum(old.SCRIPT), "arms": list(ORDER)}


fit.config = config


def targets(scores):
    import numpy as np

    parsed = old.targets(scores)
    anchor = parsed[old.HARD].reshape(-1, 8, 3)
    source = parsed[old.SOFT].reshape(-1, 8, 3)
    # Remove each group's action preference while retaining signed contrasts.
    mu = anchor.mean(axis=1, keepdims=True)
    centered = source - source.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=(1, 2), keepdims=True)
    if not len(anchor) or np.any(norm < 1e-9):
        raise ValueError("Uninformative teacher group")
    scaled = centered * (np.linalg.norm(anchor - mu, axis=(1, 2), keepdims=True) / norm)
    result = {s.HARD: parsed[old.HARD]}
    for a, change in ((CENTER, centered), (SCALE, scaled), (REVERSE, -scaled)):
        values = mu + change
        if not np.allclose(values.sum(axis=2), 1) or not np.allclose(
            values.mean(axis=1, keepdims=True), mu
        ):
            raise ValueError("Unmatched contrast targets")
        result[a] = values.reshape(-1, 3)
    return result


s.targets = targets


def jobs(c):
    for j in s.jobs(c):
        extra = ()
        if j.key.startswith("record-orders-fit-"):
            extra = (old.marker(c),)
            cmd = tuple(
                "--teacher-change-fit" if token == "--record-order-fit" else token
                for token in j.command
            )
        else:
            cmd = j.command
        yield replace(
            j,
            key=j.key.replace("record-orders-", "teacher-change-"),
            command=cmd,
            requires=(*j.requires, *extra),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        c, key, *args = sys.argv[1:]
        if key == "fit":
            s.train(c)
        elif key == "replies":
            trial.run(c, *args)
        elif key in fit.sessions.logic.PANELS:
            fit.sessions.independent(c, key)
        else:
            fit.sessions.run(c, key)
