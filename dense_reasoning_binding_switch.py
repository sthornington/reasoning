"""Gate an edit on a strong predicted order and retain the earlier choice elsewhere."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_reasoning_binding_wording as diagnostic
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

base = diagnostic.e
f, k, t = base.f, base.k, base.t
PARENT = base.PARENT
SCRIPT = Path(__file__)
ROOT = base.ROOT / "conditional"
DONE = ROOT / "packed.json"
CHOOSE, LETTER, FLIP, MIRROR = ARMS = (
    "if-b-first",
    "if-b-letter",
    "if-b-wrong",
    "if-a-first",
)
LO, HI, GAIN = 0.60, 1.00, 12.0


def directions(weights, arm):
    """Use the same scores as the two failed unconditional fits."""
    goal, pos, order, one, old = weights
    expected = {CHOOSE: -pos, LETTER: goal, FLIP: pos, MIRROR: pos}[arm]
    condition = order if arm == MIRROR else -order
    return condition, one, expected - old


def build(condition, one, correction):
    """Approximate a bounded switch by the difference of two SiLU responses."""
    import numpy as np

    gates = []
    scales = GAIN * np.stack((condition - LO * one, condition - HI * one))
    err = np.zeros_like(scales)
    for _ in range(4):
        q = f.quantize(scales + err)
        err += scales - f.decode(q)
        gates.append(q)
    # Within each block of eight, down signs alternate. Reverse the residual
    # row sign to sum the two parts. The second block has the opposite signs.
    packed = np.repeat(np.stack(gates, axis=1), 2, axis=1).reshape(
        f.COUNT, f.W // 256, f.Q4
    )
    factor = f.FACTOR**2 / (4 * GAIN * (HI - LO))
    up = f.components(correction[None, :] * factor)[0]
    up[1:] = f.negate(up[1:])
    return packed, np.tile(up, (8, 1, 1))


def responses(x, gate, up):
    import numpy as np

    a = x @ f.decode(gate).T
    b = x @ f.decode(up).T
    if not np.array_equal(gate[::2], gate[1::2]) or not np.isfinite(a + b).all():
        raise ValueError("Broken conditional pair")
    return a * b / (1 + np.exp(-np.clip(a, -70, 70)))


@cache
def experiment():
    unit = isolated(base)
    unit.ROOT, unit.DONE, unit.SCRIPT, unit.ARMS = ROOT, DONE, SCRIPT, ARMS
    fit = isolated(f)
    fit.terms, fit.materialize, fit.activation = directions, build, responses
    unit.f = fit
    previous = unit.config

    @cache
    def config():
        diagnostic.checked()
        base.checked()
        return {
            **previous(),
            "base": checksum(base.SCRIPT),
            "prior": read(base.DONE)["digest"],
            "diagnostic": read(diagnostic.DONE)["digest"],
            "thresholds": [LO, HI, GAIN],
        }

    unit.config = config
    unit.runtime = runtime
    return unit


@cache
def runtime():
    unit = isolated(base.e)
    unit.ROOT = ROOT / "general"
    unit.ARMS, unit.pack, unit.swap = ARMS, experiment(), experiment().swap
    return unit


def gameplay(fresh=False):
    return experiment().gameplay(fresh)


def jobs():
    for task in experiment().jobs():
        if task.marker == DONE:
            task = replace(
                task,
                key="reasoning-binding-switch-fit",
                command=("bash", "run-reasoning-switch"),
                requires=(diagnostic.DONE, base.DONE),
            )
        yield task


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            experiment().fit()
        else:
            _, name, mode = sys.argv
            if mode in ("game", "fresh"):
                gameplay(mode == "fresh").run(name)
            else:
                runtime().run(name, mode)
            print("Verified conditional gate", name, mode)
