"""Independent eight-way calibration groups for studying selection at layer 13."""

import re
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_donor_testbed as additional
import dense_three_offset_trace as capture
import dense_three_roles as roles
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

cases = roles.control.cases
SCRIPT = Path(__file__)
ROOT = roles.ROOT / "calibration"
READY = ROOT / "inputs.json"
SEED = 36148731
ENTITY = re.compile(r"\b([AMUWYZ])(\d{2})\b")
NAMES = dict(zip("AMUWYZ", "BCDHKV", strict=True))


@cache
def questions():
    z = isolated(cases)
    z.SEED = SEED
    out = []
    for q in z.questions():
        prompt, n = ENTITY.subn(lambda m: NAMES[m[1]] + m[2], q.prompt)
        if n != 3 or ENTITY.search(prompt):
            raise ValueError("Unrecognized record names")
        out.append(q._replace(prompt=prompt))
    if len({q.prompt for q in out}) != cases.N:
        raise ValueError("Repeated calibration question")
    roles.project(out, [0] * cases.N)
    return out


@cache
def inputs():
    z = isolated(cases)
    z.ROOT, z.READY, z.SEED, z.questions = ROOT, READY, SEED, questions
    config = z.config
    z.config = lambda: {
        **config(),
        "calibration": checksum(SCRIPT),
        "test_inputs": [read(p)["digest"] for p in (cases.READY, additional.READY)],
    }
    check = z.checked

    @cache
    def checked(file=READY):
        ids = check(file)
        used = set(map(tuple, ids))
        for held in (cases.checked(), additional.checked()):
            if used.intersection(map(tuple, held)):
                raise ValueError("Reused a held-out question")
        return ids

    z.checked = checked
    return z


def indices(kind):
    if kind not in cases.FAMILIES:
        raise ValueError("Unknown calibration family")
    part = [i for i, q in enumerate(questions()) if q.kind == kind]
    if len(part) != capture.N:
        raise ValueError("Incorrect calibration count")
    return part


@cache
def recorder(kind):
    part = indices(kind)
    z = isolated(capture)
    path = ROOT / (kind + ".json")
    z.READY = path

    def seq():
        ids = inputs().checked()
        return {kind: [ids[i] for i in part]}

    z.data = SimpleNamespace(TRAIN=kind, checked=seq)
    z.config = lambda: {
        **capture.config(),
        "split": kind,
        "collector": checksum(SCRIPT),
        "source": read(READY)["digest"],
    }
    original = z.checked
    z.checked = lambda file=path: original(file)
    return z


def jobs():
    from campaign import Work

    yield Work(
        "record-role-calibration",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--record-role-inputs",
        ),
        (cases.READY, additional.READY),
    )
    for kind in cases.FAMILIES:
        yield Work(
            "record-role-states-" + kind,
            ROOT / (kind + ".json"),
            (*capture.t.j.c.d.job().command[:-2], SCRIPT.name, kind),
            (READY, capture.READY, capture.BUILD),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            (kind,) = sys.argv[1:]
            recorder(kind).run()
        else:
            inputs().prepare()
