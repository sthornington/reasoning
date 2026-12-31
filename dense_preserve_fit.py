"""Protect old decisions during a new edit, with an isometric control."""

import sys
from functools import cache
from pathlib import Path

import dense_station_fit as source
from binding_portable import checksum
from width_study import read

cap, c, trial, cases = source.cap, source.c, source.trial, source.cases
base, spare, prior, probes = source.base, source.spare, source.prior, source.probes
FILES, RESET = source.FILES, source.RESET
DIRECT, DONOR, MOCK, MOCK_DONOR = RULES = (
    "keep",
    "keep-wide",
    "reflect",
    "reflect-wide",
)
ARMS = (*RULES, RESET)
SEED = 271986


def marker(k):
    return base.marker(k).parent / "preserve-decisions" / "fit.json"


def path(k, arm):
    if arm not in RULES:
        raise ValueError("Unknown protection")
    return marker(k).parent / (arm + ".gguf")


def config(k):
    return {
        "code": checksum(Path(__file__)),
        "station": source.config(k),
        "protected": read(cap.stage(k).marker(k))["digest"],
        "seed": SEED,
    }


def primary(k, width):
    import numpy as np

    if cap.PRIMARY != 480:
        raise ValueError("Changed old training split")
    rows = (
        np.fromfile(
            cap.stage(k).trace(k), dtype="<f4", count=cap.PRIMARY * (width + base.d.DIM)
        )
        .reshape(cap.PRIMARY, width + base.d.DIM)
        .astype(float)
    )
    return (
        rows[:, :width] / np.sqrt(np.mean(rows[:, width:] ** 2, axis=1) + 1e-5)[:, None]
    )


def targets(*args):
    return source.targets(*args)[:, [0, 1, 0, 1]]


def reflected(old):
    import numpy as np

    return old * np.random.default_rng(SEED).choice([-1, 1], size=old.shape[1])


def protect(x, guards, shifts, old):
    import numpy as np

    if shifts.shape != (len(x), 4) or not np.array_equal(shifts[:, :2], shifts[:, 2:]):
        raise ValueError("Unmatched targets")
    return np.column_stack(
        [
            source.solve(x, np.vstack([guards, more]), shifts[:, :2])
            for more in (old, reflected(old))
        ]
    )


@cache
def driver(k):
    study = cap.parent.isolated(source)
    study.marker, study.path, study.config = marker, path, config
    study.targets, study.RULES, study.ARMS = targets, RULES, ARMS
    study.solve = lambda x, g, y: protect(x, g, y, primary(k, x.shape[1]))
    return study


def checked(k, file=None):
    return driver(k).checked(k, file)


def jobs():
    from campaign import Work

    for w, k in zip(source.jobs(), FILES, strict=True):
        yield Work(
            "preserve-fit-" + k,
            marker(k),
            (*w.command[:-2], "--preserve-fit", k),
            w.requires,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        driver(sys.argv[1]).run(sys.argv[1])
