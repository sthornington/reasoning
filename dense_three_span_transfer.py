"""Check interference on sealed reasoning prompts using the same command decoder."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_format_trial as plain
import dense_three_span_trial as x
import dense_three_transfer as panel
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, e, g = x.t, x.edit, x.d.refit
SCRIPT = Path(__file__)
ROOT = x.ROOT / "reasoning"
ZERO, UNGATED, GATED, JOINT, RESET = ORDER = (t.e.BASE, g.MIX, e.BASE, e.BOTH, e.RESET)
PLAIN = plain.marker(plain.LONG, plain.edit.PLUS)


def weights(arm):
    if arm in (ZERO, RESET):
        return t.e, ZERO
    if arm == UNGATED:
        return g, UNGATED
    if arm in (GATED, JOINT):
        return e, arm
    raise ValueError("Unknown reasoning condition")


def vector(arm):
    source, key = weights(arm)
    return source.path(key)


@cache
def inputs():
    seq = panel.stage().ids()
    used = set(map(tuple, e.capture.inputs() + t.inputs() + x.inputs()))
    if (
        len(seq) != panel.N
        or any(tuple(q) in used for q in seq)
        or len(seq) + len(t.b.d.source.repeats(panel.N)) > 1440
    ):
        raise ValueError("Reasoning transfer inputs changed or overlap")
    return seq


def config(arm):
    source, key = weights(arm)
    return {
        "script": checksum(SCRIPT),
        "runner": x.stage().built(),
        "model": plain.edit.deployment(plain.edit.PLUS)[1],
        "arm": arm,
        "weight": source.checked()["files"][key],
        "fit": read(source.READY)["digest"],
        "panel": digest(inputs()),
        "plain": read(PLAIN)["digest"],
        "span": read(x.stage().marker(e.RESET))["digest"],
    }


def checked(arm, file=None):
    path = stage().marker(arm)
    doc = t.j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Damaged reasoning transfer")
    out = t.b.parse(raw.read_bytes(), panel.N)
    if arm == ZERO and out[0] != plain.checked(plain.LONG, plain.edit.PLUS)[0]:
        raise ValueError("Zero gain changed the plain student")
    if arm == RESET and out[0] != checked(ZERO)[0]:
        raise ValueError("Failed reasoning restoration")
    return out


@cache
def stage():
    z = t.f.p.tr.trial.isolate(t)
    z.ROOT, z.N = ROOT, panel.N
    z.e = SimpleNamespace(ORDER=ORDER, path=vector)
    z.inputs, z.config, z.checked = inputs, config, checked
    z.binary = x.stage().binary
    return z


def jobs():
    from campaign import Work

    deps = [
        plain.marker(plain.LONG, plain.edit.RESET),
        PLAIN,
        x.stage().marker(e.RESET),
    ]
    for arm in ORDER:
        path = stage().marker(arm)
        yield Work(
            "span-reasoning-" + arm,
            path,
            (*t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        stage().run(sys.argv[1])
