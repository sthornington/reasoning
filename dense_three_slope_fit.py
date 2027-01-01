"""Train the same eight rows directly on contrasts in the teacher's votes."""

import sys
from pathlib import Path

import dense_three_quartet_fit as earlier
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
MEAN, SCALE, PAIRS, ALL, ROTATE = EDITS = (
    earlier.model.MEAN,
    "scale",
    "pairs",
    "separate",
    "unlinked",
)
EXTRA = 8
driver = isolated(earlier)
model = isolated(earlier.model)
model.ROTATE, model.EDITS = ROTATE, EDITS
fit = driver.fit
fit.ROOT = earlier.fit.ROOT / "slope"
fit.model = driver.model = model
fit.EDITS = EDITS
fit.METHODS = (fit.FULL, *EDITS)
fit.ORDER = (fit.BASE, *fit.METHODS, fit.RESET)
_config = driver.config


def loss(y, signed, targets, links):
    """Enforce the sign of teacher differences, holding other evidence fixed."""
    import numpy as np

    mean, grad = model.parent.loss(y, signed, targets, None)
    if links is None:
        return mean, grad
    a, ids = links
    if a == SCALE:
        return (1 + EXTRA) * mean, (1 + EXTRA) * grad
    if a not in (PAIRS, ALL, ROTATE):
        raise ValueError("Unknown slope")
    low, high = ids[:, :2].ravel(), ids[:, 2:].ravel()
    if a == ALL:
        low = np.repeat(low, 2)
        high = ids[:, [2, 3, 2, 3]].ravel()
    # Absolute vote gaps weight the difference. Equal votes have zero influence.
    signal = (y[high] - y[low]) / 2
    votes = (signed[high] - signed[low]) / 2
    goal = (targets[high] + targets[low]) / 2
    value, dy = model.parent.loss(signal, votes, goal, None)
    factor = EXTRA * len(y) / len(high)
    diff = np.bincount(high, weights=dy, minlength=len(y))
    diff -= np.bincount(low, weights=dy, minlength=len(y))
    return mean + factor * value, grad + factor * 0.5 * diff


def config(c):
    return {
        **_config(c),
        "slope": checksum(SCRIPT),
        "first": read(earlier.fit.marker(c))["digest"],
        "extra": EXTRA,
    }


model.engine.loss = loss
fit.config = driver.config = config


def jobs():
    from campaign import Work

    for c in fit.CUTS:
        yield Work(
            "slope-fit-" + c,
            fit.marker(c),
            ("flock", ".local/twin-fit.lock", "./run-block-cut", "--slope-fit", c),
            (earlier.fit.marker(c),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (cut,) = sys.argv[1:]
        earlier.checked(cut)
        driver.run(cut)
