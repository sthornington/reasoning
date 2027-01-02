"""Reopen one seven-block deployment per edit. Compare each action with activation replay."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_exit_transfer as u
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
m, e, surgery = u.m, u.e, u.surgery
t = e.trial
a, n, p, f = u.a, u.n, u.p, u.f
ROOT = m.ROOT / "deployment"
D = 7
SAMPLE = 4
ORDER = (
    m.BASE,
    m.DEEP,
    m.SELF,
    m.SHAM,
    f.SIGNAL,
    surgery.DROP,
    surgery.SHAM,
    surgery.MATCH,
    surgery.FIT,
)
CPU, GPU = t.CPU, t.GPU


def head(d, arm):
    if d != D or arm not in ORDER:
        raise ValueError("Invalid seven-block condition")
    return f.head(d, arm) if arm == f.SIGNAL else u.head(d, arm)


def settings(device):
    if device not in t.t.BACKENDS:
        raise ValueError("Unexpected backend")
    return [(D, arm) for arm in ORDER]


def tokenized(device):
    out = []
    for s in a.TEST:
        a.checked(s)
        ref = a.source()
        ids = n.check_rows(ref.marker(s), ref.STORAGE, 384)[0]
        lookup = dict(zip(a.requests(s), ids, strict=True))
        out.extend(lookup[k] for k in p.all_requests(stage().rows(device, s)))
    return out


def config(device, i):
    _, arm = stage().condition(device, i)
    for s in a.TEST:
        u.checked(s)
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "base": checksum(a.z.SCRIPT),
        "native": t.native.built(),
        "source": a.t.checked(CPU)[a.z.EDGE][0],
        "file": checksum(head(D, arm)),
        "trials": [read(u.marker(s))["digest"] for s in a.TEST],
        "arm": arm,
        "depth": D,
        "backend": device,
        "index": i,
    }


@cache
def stage():
    v = isolated(t)
    v.SCRIPT, v.ROOT, v.SAMPLE = SCRIPT, ROOT, SAMPLE
    v.settings = settings
    v.forms = lambda device: a.TEST
    v.tokenized = tokenized
    v.f = SimpleNamespace(head=head, c=f.c)
    v.config = config
    v.validate = validate
    return v


def marker(device, i):
    return stage().marker(device, i)


def expected(arm, s):
    if arm == f.SIGNAL:
        source = e
    else:
        source = u
    size = n.FLOATS.size * 384
    i = source.KEYS.index((D, arm))
    payload = (
        source.marker(s).with_suffix(".bin").read_bytes()[i * size : (i + 1) * size]
    )
    return dict(zip(a.requests(s), n.FLOATS.iter_unpack(payload), strict=True))


def agreement(device, i):
    _, arm = stage().condition(device, i)
    scores = []
    for s in a.TEST:
        recorded = expected(arm, s)
        scores.extend(recorded[k] for k in p.all_requests(stage().rows(device, s)))
    payload = (
        marker(device, i)
        .with_suffix(".bin")
        .read_bytes()[: len(scores) * n.FLOATS.size]
    )
    matched = 0
    error = 0.0
    for pre, now in zip(scores, n.FLOATS.iter_unpack(payload), strict=True):
        matched += int(f.c.orig.act(pre) == f.c.orig.act(now))
        error = max(error, max(abs(x - y) for x, y in zip(pre, now, strict=True)))
    return len(scores), matched, error


@cache
def validate(device):
    data = {}
    body = t.validate(CPU)[D, f.BASE][0]
    for i, key in enumerate(settings(device)):
        result = stage().checked(device, i)
        if result[0] != body:
            raise ValueError("Changed physical backbone")
        data[key] = (*result, agreement(device, i))
    if stage().checked(device, len(ORDER))[:2] != stage().checked(device, 0)[:2]:
        raise ValueError("Unrestored seven-block student")
    return data


def jobs():
    from campaign import Work

    yield from u.jobs()
    deps = tuple(u.marker(s) for s in a.TEST) + (t.marker(CPU, len(t.settings(CPU))),)
    yield Work(
        "portable-exit-mentor-pilot",
        marker(CPU, len(ORDER)),
        ("flock", ".local/mentor-exit.lock", "python3", "-Bu", SCRIPT.name, CPU),
        deps,
    )
    job = n.z.trial.prior.job()
    prev = t.marker(GPU, len(t.settings(GPU)))
    for i in range(len(ORDER) + 1):
        dest = marker(GPU, i)
        yield replace(
            job,
            key="portable-exit-mentor-physical-" + str(i),
            marker=dest,
            command=(*job.command[:-2], SCRIPT.name, GPU, str(i)),
            requires=(*deps, prev),
        )
        prev = dest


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
            raise ValueError("Expected benchmark and device")
