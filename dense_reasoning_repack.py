"""Test the same independently reloaded files on disjoint problems."""

import sys
from functools import cache
from pathlib import Path

import dense_reasoning_mixed as m
import dense_reasoning_transfer as repeat
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, t, z, MODE = m.b, m.t, m.z, m.MODE
ROOT = m.ROOT / "independent"
ARMS = (t.BOTH, t.SHAM, z.UNIFORM, t.LIVE, t.SIGNAL)


def source(arm):
    if arm not in ARMS:
        raise ValueError("Unknown file")
    return z if arm == z.UNIFORM else m.study()


@cache
def config(arm, mode):
    if mode != MODE:
        raise ValueError("Expected direct mode")
    repeat.checked()
    original = source(arm)
    original.validated(arm, mode)
    return {
        "driver": checksum(SCRIPT),
        "file": read(original.marker(arm, mode))["digest"],
        "source": original.config(arm, mode),
        "transfer": read(repeat.DONE)["digest"],
        "forms": [b.digest(repeat.cohort().panel(s)) for s in b.FORMS],
    }


@cache
def study(arm):
    original = source(arm)
    unit = isolated(z)
    unit.ROOT, unit.ARMS, unit.codec = ROOT, (arm,), original.codec
    unit.config, unit.build = config, original.build
    validate, stage = unit.validated, unit.stage

    @cache
    def trial(key, form):
        if arm != key or form not in b.FORMS:
            raise ValueError("Unexpected panel")
        model = stage(arm, form)
        model.panel = repeat.cohort().reference(form).panel
        return model

    def checked(key, mode, file=None):
        actual = validate(key, mode, file)
        expected = original.validated(key, mode)
        if any(
            actual[field] != expected[field]
            for field in ("model", "parameters", "weights", "package")
        ):
            raise ValueError("Rebuilt model differs")
        return actual

    unit.validated, unit.stage = checked, trial
    return unit


def jobs():
    from campaign import Work

    for arm in ARMS:
        yield Work(
            "reasoning-repack-" + arm,
            study(arm).marker(arm, MODE),
            ("./torch-run", SCRIPT.name, arm),
            (repeat.DONE, source(arm).marker(arm, MODE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) != 2:
            raise ValueError("One file required")
        key = sys.argv[1]
        print("Repeated unchanged file", key, study(key).run(key, MODE)["weights"])
