"""Repeat frozen matrix plans and shuffle the teacher allocation within each projection type."""

import random
import sys
from functools import cache
from pathlib import Path

import dense_reasoning_matrix as m
import dense_reasoning_output_eval as test
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, d, MODE = m.b, m.d, m.MODE
ROOT = m.ROOT / "verification"
CONTROLS = ("teacher-shuffle-a", "teacher-shuffle-b", "teacher-shuffle-c")
SEEDS = (125631, 61281, 918231)
ARMS = (d.TEACHER, d.SELF, d.SHUFFLE, d.FLAT, *CONTROLS)


def shuffled(plan, seed):
    m.validate(plan, d.N)
    result = plan.copy()
    rng = random.Random(seed)
    for i in range(3):
        channels = plan[i::3]
        rng.shuffle(channels)
        result[i::3] = channels
    return result


@cache
def layouts():
    original = d.checked()["layouts"]
    new = {
        a: shuffled(original[d.TEACHER], seed)
        for a, seed in zip(CONTROLS, SEEDS, strict=True)
    }
    out = {**original, **new}
    if len({tuple(v) for v in out.values()}) != len(ARMS):
        raise ValueError("Repeated allocation")
    return out


def initial(arm):
    return m.study() if arm in d.ARMS else study(test.INITIAL)


@cache
def study(panel):
    if panel not in test.PANELS:
        raise ValueError("Unexpected panel")
    clone = isolated(m)
    clone.ROOT = ROOT / panel
    clone.d = isolated(d)
    clone.d.ARMS = CONTROLS if panel == test.INITIAL else ARMS
    clone.d.checked = lambda: {"layouts": layouts()}
    unit = clone.study()
    base, stage = unit.config, unit.stage

    @cache
    def config(arm, mode):
        previous = None
        if panel == test.OTHER:
            test.repeat.checked()
            parent = initial(arm)
            parent.validated(arm, mode)
            previous = read(parent.marker(arm, mode))["digest"]
        return {
            **base(arm, mode),
            "study": checksum(SCRIPT),
            "panel": panel,
            "earlier": previous,
            "requests": [b.digest(test.cohort(panel).panel(f)) for f in b.FORMS],
        }

    @cache
    def trial(arm, form):
        t = stage(arm, form)
        t.panel = test.cohort(panel).reference(form).panel
        return t

    def checked(arm, mode, file=None):
        data = b.ref.STORE.load(file or unit.marker(arm, mode), config(arm, mode))
        if set(data) != {
            "weights",
            "package",
            "model",
            "parameters",
            "peak",
            "load",
            "forms",
        }:
            raise ValueError("Invalid repeat")
        m.check_size(data)
        references = []
        for form in b.FORMS:
            run = trial(arm, form)
            values = run.checked(mode)
            if any(
                n != b.ref.limit(mode)
                for _, n, stop in values[1] + values[2]
                if not stop
            ):
                raise ValueError("Short unfinished generation")
            references.append(read(run.marker(mode))["digest"])
        if data["forms"] != references:
            raise ValueError("Mismatched response records")
        if panel == test.OTHER:
            orig = initial(arm).validated(arm, mode)
            if any(
                data[k] != orig[k]
                for k in ("model", "weights", "package", "parameters")
            ):
                raise ValueError("Rebuilt different checkpoint")
        return data

    unit.config, unit.stage, unit.validated = config, trial, checked
    return unit


def jobs():
    from campaign import Work

    order = [(test.OTHER, k) for k in ARMS if k in d.ARMS]
    order.extend((p, k) for k in CONTROLS for p in test.PANELS)
    for panel, arm in order:
        deps = [d.DONE, m.study().marker(d.TEACHER, MODE)]
        if panel == test.OTHER:
            deps.extend((test.repeat.DONE, initial(arm).marker(arm, MODE)))
        yield Work(
            f"reasoning-matrix-{panel}-{arm}",
            study(panel).marker(arm, MODE),
            ("env", "REASONING_SHM=3g", "./torch-run", SCRIPT.name, panel, arm),
            tuple(dict.fromkeys(deps)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        _, panel, arm = sys.argv
        print("Verified allocation", panel, arm, study(panel).run(arm, MODE)["weights"])
