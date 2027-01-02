"""Evaluate frozen original, pooled and projected heads on disjoint cases."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_replication as r
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
m, t, p, n, fit = r.m, r.t, r.p, r.n, r.fit
z = t.z
ROOT = r.ROOT / "test"


@cache
def cpu():
    # Give the replay code fresh input and file namespaces. Reuse the
    # identical trained projections and the original label-free inference.
    obj = isolated(m).cpu()
    obj.SCRIPT = SCRIPT
    obj.ROOT = ROOT / "replay"
    obj.TEST = r.TEST
    obj.panel = r
    obj.p = SimpleNamespace(panel=r.panel, TEST=r.TEST)
    obj.cap = r.capture()
    reader = isolated(fit.f)
    reader.cap = obj.cap
    reader.panel = r
    obj.f.load_states = reader.load_states
    obj.f.ARMS = r.ARMS
    old = obj.spec

    def config(s):
        return {**old(s), "driver": checksum(m.SCRIPT), "prompts": r.validate()}

    obj.spec = config
    return obj


def marker(a):
    if a not in r.ARMS:
        raise ValueError("Wrong replica")
    return ROOT / "gpu" / (a + ".json")


def requests():
    return [k for s in r.TEST for k in r.requests(s)]


def specs(a):
    fit.checked()
    m.checked(fit.RESET)
    return {
        "script": checksum(SCRIPT),
        "panels": r.validate(),
        "data": checksum(r.SCRIPT),
        "checkpoint": read(m.marker(fit.RESET))["digest"],
        "weights": checksum(fit.head(a)),
        "arm": a,
        "cpu": [read(r.capture().marker(s))["digest"] for s in r.TEST],
    }


@cache
def checked(a, file=None):
    d = marker(a)
    if n.STORE.load(file or d, specs(a)) != n.hashes(d):
        raise ValueError("Invalid GPU verification")
    size = len(requests())
    ids, sec, rss = n.check_rows(d, n.FLOATS.size, size)
    expected = []
    cap = r.capture()
    for s in r.TEST:
        cap.checked(s)
        expected.extend(n.check_rows(cap.marker(s), cap.STORAGE, len(r.requests(s)))[0])
    if ids != expected:
        raise ValueError("CPU and GPU requests differ")
    raw = d.with_suffix(".bin").read_bytes()[:-16]
    if (
        a == fit.RESET
        and raw != marker(fit.BASE).with_suffix(".bin").read_bytes()[:-16]
    ):
        raise ValueError("Unrestored action model")
    turns = [
        fit.c.orig.act(v) for v in n.FLOATS.iter_unpack(raw[: size * n.FLOATS.size])
    ]
    return (
        {
            s: cpu().play(s, turns[i * 384 : (i + 1) * 384])
            for i, s in enumerate(r.TEST)
        },
        sec,
        rss,
    )


def trial(a):
    d = marker(a)
    if d.exists():
        return checked(a)
    cfg = specs(a)
    backend = isolated(t)
    backend.inputs = lambda device: requests()
    backend.dest = lambda device, arm: d.with_suffix(".bin")
    backend.f = SimpleNamespace(BASE=a, head=fit.head)
    with (
        z.export.engine().active(fit.f.MODEL) as files,
        z.opened(files, z.EDGE) as (paths, info),
    ):
        if info != t.checked(t.GPU)[z.EDGE][0]:
            raise ValueError("Changed 11-block model")
        results = backend.bench(t.GPU, z.EDGE, paths)
    n.STORE.save(d, cfg, results, lambda tmp: checked(a, tmp))
    print("Verified fresh three-form decisions", a, len(requests()), flush=True)


def jobs():
    yield r.job()
    job = fit.job()
    dest = cpu().marker(r.NEW)
    yield replace(
        job,
        key="portable-replication-replay",
        marker=dest,
        command=(*job.command[:-1], "--action-repeat"),
        requires=(r.job().marker,),
    )
    start = n.z.trial.prior.job()
    for a in r.ARMS:
        yield replace(
            start,
            key="portable-replication-" + a,
            marker=marker(a),
            command=(*start.command[:-2], SCRIPT.name, a),
            requires=(dest,),
        )
        dest = marker(a)
    teacher = p.job()
    yield replace(
        teacher,
        key="portable-replication-teacher",
        marker=r.reference(r.NEW).marker(p.ref.LONG),
        command=(*teacher.command[:-2], SCRIPT.name, "teacher"),
        requires=(dest, teacher.marker),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["replay"]:
            cpu().ROOT.mkdir(parents=True, exist_ok=True)
            for s in r.TEST:
                cpu().run(s)
        elif sys.argv[1:] == ["teacher"]:
            r.validate()
            model = p.ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
            for mode in p.ref.MODES:
                for s in r.TEST:
                    ref = r.reference(s)
                    ref.ROOT.mkdir(exist_ok=True, parents=True)
                    ref.run(mode, model)
        else:
            trial(*sys.argv[1:])
