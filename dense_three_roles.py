"""Project crossed activation measurements onto shared and requested quantities."""

import math
import sys
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_three_boundary_trial as control
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = control.ROOT / "record-role"
PANEL, MODEL = control.CROSS, control.gain.RESCALE
NATIVE, RESTORE = "native", "restore"
GAINS = {"common": 0, "select": 1, "opposite": -1, "boost": 8, "invert": -8}
ORDER = (NATIVE, *GAINS, RESTORE)
logic = control.logic


def contrasts(case):
    """Two orthogonal columns, each with squared length four in one group."""
    return case.left + case.right - 1, (1 - 2 * case.query) * (case.left - case.right)


def project(cases, signals):
    """Return mean, common and selection contributions for each measurement."""
    groups = defaultdict(dict)
    cube = set(product(range(2), repeat=3))
    for i, (q, s) in enumerate(zip(cases, signals, strict=True)):
        group = groups[q.kind, q.world, q.limit, q.direction, q.code]
        key = q.query, q.left, q.right
        if key not in cube or key in group or not math.isfinite(s):
            raise ValueError("Invalid or repeated measurement")
        group[key] = (i, s, *contrasts(q))
    rows = [None] * len(cases)
    if not rows:
        raise ValueError("Missing inputs")
    for group in groups.values():
        if group.keys() != cube:
            raise ValueError("Incomplete measurements")
        mean = math.fsum(s for _, s, _, _ in group.values()) / 8
        shared = math.fsum(s * a for _, s, a, _ in group.values()) / 4
        role = math.fsum(s * b for _, s, _, b in group.values()) / 4
        for i, _, a, b in group.values():
            rows[i] = mean, a * shared, b * role
    return rows


@cache
def reference():
    control.checked(PANEL, control.gain.RESET)
    return control.checked(PANEL, MODEL)[:2]


@cache
def requests(arm):
    if arm not in ORDER:
        raise ValueError("Unregistered intervention")
    raw = control.requests(PANEL)
    if arm not in GAINS:
        return raw
    triples = project(control.cases.questions(), reference()[1])
    return [
        [1, logic.WORD.unpack(logic.FLOAT.pack(c + a + GAINS[arm] * b))[0], *ids[2:]]
        for (c, a, b), ids in zip(triples, raw, strict=True)
    ]


def validate(arm, result, original, common):
    replies, signals = result[:2]
    if signals != original[1]:
        raise ValueError("Changed the signal before delivery")
    if arm in (NATIVE, RESTORE) and replies != original[0]:
        raise ValueError("Natural reply changed")
    for q, current, baseline, null in zip(
        control.cases.questions(), replies, original[0], common, strict=True
    ):
        if arm in GAINS and q.left == q.right and current != null:
            raise ValueError("Selection changed an inactive control")
        if current[0][0] == baseline[0][0] and current != baseline:
            raise ValueError("Continuation drift after identical first token")


@cache
def stage(arm):
    if arm not in ORDER:
        raise ValueError("Unknown stage")
    z = isolated(control)
    z.ROOT, z.ARMS = ROOT, {PANEL: ORDER}
    z.gain = SimpleNamespace(**vars(control.gain))
    z.gain.BASE, z.gain.RESET = NATIVE, RESTORE
    z.gain.adapter = lambda _: control.gain.adapter(MODEL)
    z.gain.head = lambda _: control.gain.head(MODEL)
    z.requests = lambda panel: requests(arm)
    z.spec = lambda name: {
        **control.spec(MODEL),
        "intervention": name,
        "projection": checksum(SCRIPT),
        "signal": read(control.marker(PANEL, MODEL))["digest"],
    }
    check = z.checked

    @cache
    def checked(panel, name, file=None):
        if panel != PANEL or (name != arm and (arm, name) != (RESTORE, NATIVE)):
            raise ValueError("Wrong intervention")
        result = check(panel, name, file)
        common = (
            stage("common").checked(PANEL, "common")[0]
            if name in GAINS and name != "common"
            else result[0]
        )
        validate(name, result, reference(), common)
        return result

    z.checked = checked
    return z


def jobs():
    from campaign import Work

    deps = [control.marker(PANEL, control.gain.RESET), control.runner.BUILD]
    for arm in ORDER:
        path = stage(arm).marker(PANEL, arm)
        yield Work(
            "record-role-" + arm,
            path,
            (*control.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (name,) = sys.argv[1:]
        stage(name).run(PANEL, name)
