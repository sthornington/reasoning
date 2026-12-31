"""Match guard counts at different steps of a disjoint evidence task."""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_evidence_states as d
import dense_switch_quiet as h
from binding_portable import checksum
from width_study import read

r, a, j, c = h.r, h.a, h.j, h.c
SCRIPT = Path(__file__)
ROOT = h.ROOT / "steps"
READY = ROOT / "exports.json"
MODES = ("early", "late", "both")


@cache
def capture():
    z = j.d.previous.isolate(r)
    z.ROOT = ROOT / "trace"
    z.TOTAL = d.N
    z.REPEATS = tuple(range(0, d.N, 64))
    z.SPLITS = ("history",)
    z.origin = SimpleNamespace(
        inputs=lambda: {"history": [seq for seq, _ in d.checked()]}
    )

    def cfg(m):
        if m != c.BASE:
            raise ValueError("Expected original file")
        return {
            "reader": checksum(r.SCRIPT),
            "driver": checksum(SCRIPT),
            "ref": r.deployment(c.BASE)[1],
            "exe": c.trace.built(),
            "histories": read(d.READY)["digest"],
        }

    z.config = cfg
    return z


def ids(m):
    if m not in MODES or len(d.STEPS) != 8 or d.HALF != 384:
        raise ValueError("Unknown training assignment")
    return [i for i in range(d.HALF) if m == "both" or (i % 8 < 4) == (m == "early")]


def config():
    return {
        "driver": checksum(SCRIPT),
        "guard": read(h.READY)["digest"],
        "states": read(capture().marker(c.BASE))["digest"],
    }


def path(m):
    ids(m)
    return ROOT / (m + ".gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    target = h.checked()["refs"]["full"]
    if (
        set(doc) != set(MODES)
        or len({arm["ref"]["adapter"] for arm in doc.values()}) != 3
    ):
        raise ValueError("Missing guard contrast")
    for m, arm in doc.items():
        ref = arm["ref"]
        if (
            any(ref[k] != target[k] for k in ("parameters", "model", "bytes"))
            or path(m).stat().st_size != h.path("full").stat().st_size
            or verify
            and checksum(path(m)) != ref["adapter"]
        ):
            raise ValueError("Changed deployment")
        if len(arm["stats"]) != 8 or any(
            not math.isfinite(x) or x < 0 for x in arm["stats"]
        ):
            raise ValueError("Invalid state test")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return r.deployment(c.BASE)
    return c.W, checked()[m]["ref"], (r.model(c.BASE), path(m))


def quantized(gg, tab, pair, m, states):
    import numpy as np

    target = gg.GGUFReader(str(path(m)))
    weights = {v.name: v.data for v in target.tensors}
    inputs = states * (np.sqrt(a.WIDTH) * tab[a.NORM].data.ravel().astype(float))

    def actual(name):
        t = tab[name]
        old = gg.dequantize(t.data.reshape(a.HIDDEN, -1)[pair], t.tensor_type).astype(
            float
        )
        return (
            inputs
            @ (
                old
                + weights[name + a.B][pair].astype(float)
                @ weights[name + a.A].astype(float)
            ).T
        )

    g, u = actual(a.GATE), actual(a.UP)
    signal = g / (1 + np.exp(-np.clip(g, -100, 100))) * u
    v = signal[:, 0] - signal[:, 1]
    return [
        float(np.max(np.abs(v[ids(m)]))),
        *(
            float(np.sqrt(np.mean(v[[i + d.HALF for i in ids(k)]] ** 2)))
            for k in MODES[:2]
        ),
    ]


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    h.checked(verify=True)
    z = capture()
    z.checked(c.BASE, verify=True)
    c.checked(c.BASE, verify=True)
    r.checked(c.BASE, verify=True)
    gg = bit_tensors.library()
    _, ref, files = r.deployment(c.BASE)
    r.t.a.verify(ref, files)
    x, guards = h.states()
    tab = {t.name: t for t in gg.GGUFReader(str(files[0])).tensors}
    mem = np.memmap(
        z.marker(c.BASE).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(d.N + len(z.REPEATS), c.trace.stride(c.W) // 4),
    )
    start = a.LAYER * 2 * a.WIDTH
    states = mem[: d.N, start : start + a.WIDTH].astype(float)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    pair = a.checked()["pair"]
    w = h.s.study()[h.s.TRAIN]
    y = h.p.labels(w, a.f.teacher.checked(h.s.TRAIN)["rows"])
    original = (x.T @ h.p.fit(x @ x.T, np.arange(r.N), y))[:, 1:3]
    norm = np.sqrt(a.WIDTH) * tab[a.NORM].data.ravel().astype(float)[:, None]
    mats = {v.name: v.data for v in gg.GGUFReader(str(h.path("full"))).tensors}
    old = {}
    for name in (a.GATE, a.UP):
        t = tab[name]
        old[name] = gg.dequantize(
            t.data.reshape(a.HIDDEN, -1)[pair], t.tensor_type
        ).astype(float)
    data = {}
    for m in MODES:
        protected = np.vstack((guards, states[ids(m)]))
        fit = h.adjust(x, protected, original)
        g, u = (fit / norm).T
        new = dict(mats)
        for name, rows in ((a.GATE, [g, -g]), (a.UP, [u, u])):
            if not np.array_equal(mats[name + a.B][pair], np.eye(2)):
                raise ValueError("Wrong locations")
            new[name + a.A] = (np.array(rows) - old[name]).astype("<f2")
        a.write(gg, path(m), new)
        chk = quantized(gg, tab, pair, m, states)

        def product(rows, weights=new):
            gv = rows @ (norm * (old[a.GATE] + weights[a.GATE + a.A].astype(float)).T)
            up = rows @ (norm * (old[a.UP] + weights[a.UP + a.A].astype(float)).T)
            v = gv / (1 + np.exp(-np.clip(gv, -100, 100))) * up
            return v[:, 0] - v[:, 1]

        desired = np.prod(x @ original, axis=1)
        stats = [
            float(np.linalg.norm(fit) / np.linalg.norm(original)),
            float(np.max(np.abs(x @ (fit - original)))),
            float(np.max(np.abs(protected @ fit))),
            float(np.linalg.norm(product(x) - desired) / np.linalg.norm(desired)),
            float(np.max(np.abs(product(protected)))),
            *chk,
        ]
        data[m] = {
            "ref": {**h.checked()["refs"]["full"], "adapter": checksum(path(m))},
            "stats": stats,
        }
        print("Verified step correction", m, stats, flush=True)
    r.t.a.verify(ref, files)
    j.c.save(READY, cfg, data, lambda f: checked(f, True))


def jobs():
    from campaign import Work

    target = capture().marker(c.BASE)
    yield Work(
        "forms-steps-states",
        target,
        (*j.c.d.job().command[:-2], SCRIPT.name, "trace"),
        (r.marker(c.BASE), c.trace.BUILD, d.READY),
    )
    yield Work(
        "forms-steps-fit",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-steps"),
        (h.READY, target),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2 and sys.argv[1] == "trace":
            capture().run(c.BASE)
        else:
            run()
