"""Interchange gate, value or both at the first decision in the deployed student."""

import math
import struct
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gate_capture as data
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
PANEL, MODEL, ROOT = data.PANEL, data.MODEL, data.ROOT / "reply"
GATE, VALUE, BOTH, SELF, RESET = ORDER = (
    "gate",
    "value",
    "both",
    "roundtrip",
    "undo",
)
trial, logic = data.trial, data.capture.logic
control = trial.control
WORDS = struct.Struct("<12f")


def opposite(qs):
    index = {q.uid: i for i, q in enumerate(qs)}
    if len(index) != len(qs):
        raise ValueError("Duplicate request")
    return [index[q._replace(query=1 - q.query).uid] for q in qs]


def scalar(g, u):
    def swish(v):
        return v / (1 + math.exp(-v)) if v > 0 else v * math.exp(v) / (1 + math.exp(v))

    z = [swish(v) * w for v, w in zip(g, u, strict=True)]
    return (z[0] + z[1]) - (z[2] + z[3])


def swap(which, gate, value, source, other):
    if which == RESET:
        return source
    if which == BOTH:
        return [source[j] for j in other]
    if which not in (GATE, VALUE, SELF):
        raise ValueError("Unknown intervention")
    return [
        scalar(gate[j if which == GATE else i], value[j if which == VALUE else i])
        for i, j in enumerate(other)
    ]


@cache
def source():
    s = trial.stage(PANEL)
    s.checked(PANEL, trial.fit.RESET)
    return s.checked(PANEL, MODEL)[:2]


@cache
def factors():
    s = trial.stage(PANEL)
    h = source()[1]
    pairs = opposite(s.cases.questions())
    gates, ups = [None] * len(h), [None] * len(h)
    for k in data.KINDS:
        capture = data.recorder(k)
        raw = capture.checked().read_bytes()
        for local, i in enumerate(data.indices(k)):
            u = WORDS.unpack_from(raw, (local + 1) * capture.STRIDE - WORDS.size)
            ups[i], gates[i], a = u[:4], u[4:8], u[8:]
            exact = lambda x: logic.FLOAT.unpack(logic.FLOAT.pack(x))[0]
            if exact(exact(a[0] + a[1]) - exact(a[2] + a[3])) != h[i]:
                raise ValueError("Deployed scalar did not reproduce")
    back = swap(SELF, gates, ups, h, pairs)
    if any(
        not math.isclose(a, b, abs_tol=5e-4, rel_tol=2e-4)
        for a, b in zip(h, back, strict=True)
    ):
        raise ValueError("Four-channel reconstruction failed")
    return gates, ups, h, pairs


@cache
def requests(arm):
    seq = trial.stage(PANEL).requests(PANEL)
    if arm == RESET:
        return seq
    values = swap(arm, *factors())
    return [
        [1, logic.WORD.unpack(logic.FLOAT.pack(v))[0], *ids[2:]]
        for v, ids in zip(values, seq, strict=True)
    ]


@cache
def stage(arm):
    if arm not in ORDER:
        raise ValueError("Unknown gate replay")
    s = trial.stage(PANEL)
    z = isolated(control)
    z.ROOT, z.ARMS, z.CROSS, z.cases = ROOT, {PANEL: ORDER}, PANEL, s.cases
    z.gain = SimpleNamespace(**vars(control.gain))
    z.gain.adapter = lambda _: MODEL
    z.gain.head = lambda _: s.gain.head(MODEL)
    z.fit = s.fit
    z.requests = lambda panel: requests(arm)
    z.spec = lambda name: {
        **s.spec(MODEL),
        "intervention": name,
        "experiment": checksum(SCRIPT),
        "source_files": [read(j.marker)["digest"] for j in data.jobs()],
    }
    check = z.checked

    @cache
    def checked(panel, name, file=None):
        if panel != PANEL or name != arm:
            raise ValueError("Incorrect gate interchange")
        result = check(panel, name, file)
        records, signal = source()
        if result[1] != signal or (arm == RESET and result[0] != records):
            raise ValueError("Signals or rollback changed")
        if any(
            a != b and a[0][0] == b[0][0]
            for a, b in zip(records, result[0], strict=True)
        ):
            raise ValueError("Changed reply after an identical first token")
        return result

    z.checked = checked
    return z


def marker(arm):
    return stage(arm).marker(PANEL, arm)


def jobs():
    from campaign import Work

    deps = [*(j.marker for j in data.jobs()), control.runner.BUILD]
    for arm in ORDER:
        yield Work(
            "replay-selector-" + arm,
            marker(arm),
            (*control.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        stage(arm).run(PANEL, arm)
