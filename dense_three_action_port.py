"""Replay the paired projections on CPU and run them in the physical 11-block model."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_backends as fit
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
n, e, t, c, p = fit.n, fit.e, fit.t, fit.c, fit.p
z = t.z
ROOT = fit.ROOT / "deployed"


def weights(a):
    import numpy as np

    return (
        np.frombuffer(fit.head(a).read_bytes(), dtype="<f4", offset=4)
        .reshape(n.K, n.D + 1)
        .astype(float)
    )


@cache
def cpu():
    m = isolated(e)
    m.ROOT = fit.ROOT / "replay"
    m.SCRIPT = SCRIPT
    m.f = SimpleNamespace(
        ARMS=fit.ARMS,
        BASE=fit.BASE,
        RESTORE=fit.RESET,
        weights=weights,
        head=fit.head,
        DONE=fit.DONE,
        checked=fit.checked,
        MODEL=fit.f.MODEL,
        load_states=fit.f.load_states,
    )
    spec = m.spec

    def config(s):
        return {**spec(s), "eval": checksum(e.SCRIPT)}

    m.spec = config
    return m


def replay():
    for s in e.TEST:
        cpu().run(s)
        got = cpu().checked(s)[fit.BASE]
        if got != e.checked(s)[fit.f.BASE]:
            raise ValueError("Original playback did not reproduce")


def marker(a):
    if a not in fit.ARMS:
        raise ValueError("Bad weights")
    return ROOT / (a + ".json")


def config(a):
    fit.checked()
    t.checked(t.GPU)
    return {
        "script": checksum(SCRIPT),
        "runner": checksum(t.SCRIPT),
        "reference": read(t.marker(t.GPU))["digest"],
        "weights": read(fit.DONE)["digest"],
        "action": a,
        "layer": checksum(fit.head(a)),
        "cut": z.DEPTH[z.EDGE],
    }


@cache
def checked(a, file=None):
    d = marker(a)
    cfg = config(a)
    doc = n.STORE.load(file or d, cfg)
    if doc != n.hashes(d):
        raise ValueError("Changed GPU measurement")
    base = t.dest(t.GPU, z.EDGE)
    ids, sec, rss = n.check_rows(d, n.FLOATS.size, len(t.inputs(t.GPU)))
    if d.with_suffix(".ids").read_bytes() != base.with_suffix(".ids").read_bytes():
        raise ValueError("Changed GPU inputs")
    raw = d.with_suffix(".bin").read_bytes()[:-16]
    if a in (fit.BASE, fit.RESET) and raw != base.read_bytes()[:-16]:
        raise ValueError("Short policy did not restore")
    replies = [
        c.orig.act(v) for v in n.FLOATS.iter_unpack(raw[: len(ids) * n.FLOATS.size])
    ]
    return (
        {s: e.play(s, replies[i * 384 : (i + 1) * 384]) for i, s in enumerate(p.TEST)},
        sec,
        rss,
    )


def trial(a):
    d = marker(a)
    if d.is_file():
        return checked(a)
    cfg = config(a)
    m = isolated(t)
    m.dest = lambda backend, arm: d.with_suffix(".bin")
    m.f = SimpleNamespace(BASE=a, head=fit.head)
    with (
        z.export.engine().active(fit.f.MODEL) as files,
        z.opened(files, z.EDGE) as (paths, info),
    ):
        if info != t.checked(t.GPU)[z.EDGE][0]:
            raise ValueError("Changed 11-block model")
        result = m.bench(t.GPU, z.EDGE, paths)
    n.STORE.save(d, cfg, result, lambda tmp: checked(a, tmp))
    print("Verified matched GPU projection", a, flush=True)


def jobs():
    yield fit.data.job()
    yield fit.job()
    prev = fit.job()
    yield replace(
        prev,
        key="action-prefix-replay",
        marker=cpu().marker(p.TEST[-1]),
        command=(*prev.command[:-1], "--action-port"),
        requires=(fit.DONE, e.job().marker),
    )
    deps = [cpu().marker(p.TEST[-1]), t.marker(t.GPU)]
    starter = n.z.trial.prior.job()
    for a in fit.ARMS:
        yield replace(
            starter,
            key="action-prefix-deploy-" + a,
            marker=marker(a),
            command=(*starter.command[:-2], SCRIPT.name, a),
            requires=tuple(deps),
        )
        deps.append(marker(a))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["replay"]:
            replay()
        else:
            trial(*sys.argv[1:])
