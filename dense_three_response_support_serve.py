"""Deploy the frozen nine-block availability edits on the third set of families."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_response_serve as base
import dense_three_response_support_replay as h
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

f = h.fit
a, n, D, t, p = h.a, h.n, h.D, base.t, f.p
SCRIPT = Path(__file__)
ROOT = f.ROOT / "physical"
CPU, GPU = base.CPU, base.GPU
ORDER = (
    (f.m.BASE, f.PLAIN),
    (f.z.BOOST, f.PLAIN),
    (f.z.BOOST, f.LEARNED),
    (f.z.BOOST, f.CONTROL),
    (f.z.surgery.FIT, f.LEARNED),
)


def settings(device):
    if device not in (CPU, GPU):
        raise ValueError("Unknown backend")
    return [(D, arm) for arm in ORDER]


def config(device, i):
    d, arm = stage().condition(device, i)
    for s in a.TEST:
        h.checked(h.FRESH, s)
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "prior": checksum(base.SCRIPT),
        "source": a.t.checked(CPU)[a.z.EDGE][0],
        "native": t.native.built(),
        "captures": [read(h.marker(h.FRESH, s))["digest"] for s in a.TEST],
        "file": checksum(h.head(d, arm)),
        "depth": d,
        "arm": list(arm),
        "index": i,
        "device": device,
    }


@cache
def reader():
    module = isolated(base)
    module.r = SimpleNamespace(
        NEW=h.FRESH,
        source=h.source,
        marker=h.marker,
        block=lambda buf, key: h.r.block(buf, key[1], h.KEYS),
    )
    module.stage = stage
    module.settings = settings
    # The input and score readers resolve names at call time in this namespace.
    return module


@cache
def stage():
    trial = isolated(t)
    trial.SCRIPT, trial.ROOT, trial.SAMPLE = SCRIPT, ROOT, base.SAMPLE
    trial.settings, trial.config, trial.validate = settings, config, validate
    trial.tokenized = reader().tokenized
    trial.a = h.source(h.FRESH)
    trial.f = SimpleNamespace(c=f.f.c, head=h.head)
    trial.forms = lambda device: a.TEST
    return trial


def marker(device, i):
    return stage().marker(device, i)


@cache
def validate(device):
    body = t.validate(CPU)[D, f.f.BASE][0]
    records = {}
    for i, key in enumerate(ORDER):
        info, series, seconds, rss = stage().checked(device, i)
        if info != body:
            raise ValueError("Different deployment size")
        values, matched, error = reader().split(device, i)
        for s in a.TEST:
            actions = [h.g.act(v) for v in values[s]]
            if t.play(stage().rows(device, s), actions) != series[s]:
                raise ValueError("Incorrect episode replay")
        records[key] = info, series, seconds, rss, matched, error
    if stage().checked(device, len(ORDER))[:2] != stage().checked(device, 0)[:2]:
        raise ValueError("Unrestored availability pilot")
    return records


def jobs():
    from campaign import Work

    teacher = None
    for j in h.jobs():
        if j.key == "portable-exit-available-teacher":
            teacher = j
        else:
            yield j
    if teacher is None:
        raise ValueError("Missing teacher job")
    deps = tuple(h.marker(h.FRESH, s) for s in a.TEST) + (
        t.marker(CPU, len(t.settings(CPU))),
    )
    pilot = marker(CPU, len(ORDER))
    yield Work(
        "portable-exit-available-pilot",
        pilot,
        ("flock", ".local/available-pilot.lock", "python3", "-Bu", SCRIPT.name, CPU),
        deps,
    )
    prev = pilot
    parent = n.z.trial.prior.job()
    for i in range(len(ORDER) + 1):
        dest = marker(GPU, i)
        yield replace(
            parent,
            key=f"portable-exit-available-physical-{i}",
            marker=dest,
            command=(*parent.command[:-2], SCRIPT.name, GPU, str(i)),
            requires=(*deps, prev),
        )
        prev = dest
    yield teacher


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [CPU]:
            for i in range(len(ORDER) + 1):
                stage().run(CPU, i)
            validate(CPU)
        elif len(sys.argv) == 3 and sys.argv[1] == GPU:
            stage().run(GPU, int(sys.argv[2]))
        else:
            raise ValueError("Unexpected backend")
