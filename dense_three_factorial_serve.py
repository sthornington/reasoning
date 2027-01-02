"""Independent CPU and GPU executions of protected updates at a physical nine-block exit."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_exit_fit as exit_fit
import dense_three_factorial_replay as r
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

f, c = r.fit, r.panel
a, n, d, t = f.a, f.n, f.D, r.h.r.u.e.trial
SCRIPT = Path(__file__)
ROOT = c.ROOT / "deployment"
CPU, GPU = t.CPU, t.GPU
ORDER = (f.BASE, f.MAIN, f.BINARY, f.ONE, f.SHAM)


def settings(device):
    if device not in (CPU, GPU):
        raise ValueError("Unsupported backend")
    return [(d, arm) for arm in ORDER]


def config(device, i):
    depth, arm = stage().condition(device, i)
    for s in c.TEST:
        r.checked(r.CUBES, s)
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "source": a.t.checked(CPU)[a.z.EDGE][0],
        "native": t.native.built(),
        "captures": [read(r.marker(r.CUBES, s))["digest"] for s in c.TEST],
        "file": checksum(f.head(arm)),
        "depth": depth,
        "arm": arm,
        "index": i,
        "device": device,
    }


def selected(device, s):
    cases = stage().rows(device, s)
    indices = {k: i for i, k in enumerate(c.requests(s))}
    return [indices[key] for key in f.p.all_requests(cases)]


@cache
def tokenized(device):
    out = []
    for s in c.TEST:
        src = c.stage()
        src.checked(s)
        ids = n.check_rows(src.marker(s), src.source().STORAGE, c.N * 16)[0]
        out.extend(ids[j] for j in selected(device, s))
    return out


def head(depth, arm):
    if depth != d or arm not in ORDER:
        raise ValueError("Unexpected depth or intervention")
    return f.head(arm)


@cache
def stage():
    trial = isolated(t)
    trial.SCRIPT, trial.ROOT = SCRIPT, ROOT
    trial.settings, trial.config, trial.validate = settings, config, validate
    trial.tokenized = tokenized
    trial.a = c.stage()
    trial.f = SimpleNamespace(c=exit_fit.c, head=head)
    trial.forms = lambda device: c.TEST
    trial.sample = lambda device: 4 if device == CPU else c.N
    return trial


def marker(device, i):
    return stage().marker(device, i)


@cache
def validate(device):
    original = t.validate(CPU)[d, exit_fit.BASE][0]
    out = {}
    for i, arm in enumerate(ORDER):
        info, series, seconds, rss = stage().checked(device, i)
        if info != original:
            raise ValueError("Deployment differs from the original body")
        expected = []
        for s in c.TEST:
            values = r.checked(r.CUBES, s)[arm][1]
            expected.extend(values[j] for j in selected(device, s))
        raw = marker(device, i).with_suffix(".bin").read_bytes()
        rows = n.FLOATS.iter_unpack(raw[: len(expected) * n.FLOATS.size])
        matched = 0
        error = 0.0
        for actual, target in zip(rows, expected, strict=True):
            matched += int(r.h.g.act(actual) == r.h.g.act(target))
            error = max(
                error, max(abs(x - y) for x, y in zip(actual, target, strict=True))
            )
        out[arm] = (info, series, seconds, rss, matched, error)
    if stage().checked(device, len(ORDER))[:2] != stage().checked(device, 0)[:2]:
        raise ValueError("Failed physical rollback")
    return out


def jobs():
    from campaign import Work

    jobs = list(r.jobs())
    yield from jobs[:-1]
    deps = tuple(r.marker(r.CUBES, s) for s in c.TEST) + (
        t.marker(CPU, len(t.settings(CPU))),
    )
    pilot = marker(CPU, len(ORDER))
    yield Work(
        "portable-exit-factorial-pilot",
        pilot,
        ("flock", ".local/factorial-pilot.lock", "python3", "-Bu", SCRIPT.name, CPU),
        deps,
    )
    prev = pilot
    parent = n.z.trial.prior.job()
    for i in range(len(ORDER) + 1):
        dest = marker(GPU, i)
        yield replace(
            parent,
            key=f"portable-exit-factorial-physical-{i}",
            marker=dest,
            command=(*parent.command[:-2], SCRIPT.name, GPU, str(i)),
            requires=(*deps, prev),
        )
        prev = dest
    yield jobs[-1]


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
