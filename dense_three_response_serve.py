"""Reopen the nine-block model with one action layer at a time and audit both paths."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_response_gate as g
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

r, z, a, n, p = g.r, g.z, g.a, g.n, g.p
t = r.u.e.trial
SCRIPT = Path(__file__)
ROOT = z.ROOT / "physical"
D = 9
SAMPLE = 4
CPU, GPU = t.CPU, t.GPU


def settings(device):
    if device not in (CPU, GPU):
        raise ValueError("Invalid physical target")
    return [(D, arm) for arm in g.ORDER]


@cache
def tokenized(device):
    src = r.source(r.NEW)
    out = []
    for s in a.TEST:
        src.checked(s)
        stored = n.check_rows(src.marker(s), src.source().STORAGE, 384)[0]
        mapping = dict(zip(src.requests(s), stored, strict=True))
        out.extend(mapping[key] for key in p.all_requests(stage().rows(device, s)))
    return out


def config(device, i):
    d, arm = stage().condition(device, i)
    for s in a.TEST:
        r.checked(r.NEW, s)
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "source": a.t.checked(CPU)[a.z.EDGE][0],
        "native": t.native.built(),
        "inputs": [read(r.marker(r.NEW, s))["digest"] for s in a.TEST],
        "file": checksum(z.head(d, arm)),
        "partition": g.bundle(),
        "gate": checksum(g.SCRIPT),
        "depth": d,
        "arm": arm,
        "index": i,
        "device": device,
    }


@cache
def stage():
    v = isolated(t)
    v.SCRIPT, v.ROOT, v.SAMPLE = SCRIPT, ROOT, SAMPLE
    v.settings, v.config, v.validate = settings, config, validate
    v.tokenized = tokenized
    v.a = r.source(r.NEW)
    v.f = SimpleNamespace(c=r.f.c, head=z.head)
    v.forms = lambda device: a.TEST
    return v


def marker(device, i):
    return stage().marker(device, i)


def split(device, i):
    """Compare with saved intermediate activations under exactly the same token IDs."""
    src = r.source(r.NEW)
    key = settings(device)[i]
    data = {}
    matched = 0
    error = 0.0
    path = marker(device, i).with_suffix(".bin")
    payload = path.read_bytes()
    start = 0
    for s in a.TEST:
        refs = r.block(r.marker(r.NEW, s).with_suffix(".bin").read_bytes(), key)
        index = dict(zip(src.requests(s), n.FLOATS.iter_unpack(refs), strict=True))
        inputs = p.all_requests(stage().rows(device, s))
        end = start + n.FLOATS.size * len(inputs)
        data[s] = list(n.FLOATS.iter_unpack(payload[start:end]))
        for request, value in zip(inputs, data[s], strict=True):
            expected = index[request]
            matched += int(g.act(value) == g.act(expected))
            error = max(
                error, max(abs(v - w) for v, w in zip(value, expected, strict=True))
            )
        start = end
    if start != n.FLOATS.size * len(stage().inputs(device)):
        raise ValueError("Incomplete physical split")
    return data, matched, error


@cache
def validate(device):
    body = t.validate(CPU)[D, r.f.BASE][0]
    records = {}
    scores = {}
    for i, arm in enumerate(g.ORDER):
        info, results, seconds, rss = stage().checked(device, i)
        if info != body:
            raise ValueError("Different exported body")
        scores[arm], matched, error = split(device, i)
        records[arm] = (info, results, seconds, rss, matched, error)
    if stage().checked(device, len(g.ORDER))[:2] != stage().checked(device, 0)[:2]:
        raise ValueError("Original results failed to reproduce")
    combined = {}
    for s in a.TEST:
        values = {k: v[s] for k, v in scores.items()}
        combined[s] = g.apply(stage().rows(device, s), values)
        for arm, (_, series, *_) in records.items():
            if series[s] != combined[s][arm][0]:
                raise ValueError("Reconstructed different decisions")
    return records, combined


def jobs():
    from campaign import Work

    yield from r.jobs()
    deps = tuple(r.marker(r.NEW, s) for s in a.TEST) + (
        t.marker(CPU, len(t.settings(CPU))),
    )
    pilot = marker(CPU, len(g.ORDER))
    yield Work(
        "portable-exit-sort-pilot",
        pilot,
        ("flock", ".local/response-pilot.lock", "python3", "-Bu", SCRIPT.name, CPU),
        deps,
    )
    prev = pilot
    parent = n.z.trial.prior.job()
    for i in range(len(g.ORDER) + 1):
        dest = marker(GPU, i)
        yield replace(
            parent,
            key=f"portable-exit-sort-physical-{i}",
            marker=dest,
            command=(*parent.command[:-2], SCRIPT.name, GPU, str(i)),
            requires=(*deps, prev),
        )
        prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == [CPU]:
            g.bundle(create=True)
            for i in range(len(g.ORDER) + 1):
                stage().run(CPU, i)
            validate(CPU)
        elif len(sys.argv) == 3 and sys.argv[1] == GPU:
            stage().run(GPU, int(sys.argv[2]))
        else:
            raise ValueError("Unknown device")
