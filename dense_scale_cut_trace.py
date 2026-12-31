"""Check transmission of two frozen decision signals through a real width reduction."""

import math
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_pack as d
import dense_switch_repeat_trace as rep
from binding_portable import checksum
from skills_probe import digest
from width_study import read

f, h, r, j, c = d.f, d.h, d.r, d.j, d.c
s, p = f.s, h.p
SCRIPT = Path(__file__)
ROOT = d.ROOT / "states"
READY = ROOT / "comparison.json"
N = 384
PANELS = ("initial", "repeat", "history")
ORDER = (c.BASE, *d.ARMS, c.RESET)


def sources():
    return [(r, r.N), (rep.stage(), 0), (f.steps.capture(), f.HISTORY)]


def inputs():
    parts = [
        r.origin.inputs()[s.TEST],
        rep.x.student().inputs()[s.TEST],
        [seq for seq, _ in f.steps.d.checked()[f.HISTORY :]],
    ]
    if any(len(u) != N for u in parts):
        raise ValueError("Different panel")
    return {"held": [x for u in parts for x in u]}


@cache
def stage():
    z = j.d.previous.isolate(r)
    z.ROOT = ROOT
    z.TOTAL = len(PANELS) * N
    z.REPEATS = tuple(range(0, z.TOTAL, 64))
    z.ORDER = ORDER
    z.MODES = d.ARMS
    z.SPLITS = ("held",)
    z.origin = SimpleNamespace(inputs=inputs)
    z.deployment = d.deployment

    def cfg(m):
        return {
            "driver": checksum(SCRIPT),
            "recorder": checksum(r.SCRIPT),
            "native": c.trace.built(),
            "label": m,
            "ref": d.deployment(m)[1],
            "frozen": read(f.TEST)["digest"],
            "sources": [read(a.marker(c.BASE))["digest"] for a, _ in sources()],
        }

    z.config = cfg
    return z


def config():
    return {
        "script": checksum(SCRIPT),
        "projection": read(p.READY)["digest"],
        "guards": read(h.READY)["digest"],
        "states": {m: read(stage().marker(m))["digest"] for m in ORDER},
    }


def projections():
    import numpy as np

    train, guard = h.states()
    y = p.labels(s.study()[s.TRAIN], d.a.f.teacher.checked(s.TRAIN)["rows"])
    w = train.T @ p.fit(train @ train.T, np.arange(r.N), y)
    if d.a.LAYER != 23 or digest(w.tolist()) != p.checked()["results"]["23"]["hash"]:
        raise ValueError("Different projection")
    return h.adjust(train, guard, w[:, 1:3])


def trace(z, m):
    import numpy as np

    return np.memmap(
        z.marker(m).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(z.TOTAL + len(z.REPEATS), c.trace.stride(c.W) // 4),
    )[: z.TOTAL]


def sign_stats(qs, old, new, before, after):
    def gap(q, x):
        i = 4 if q.code == "word" else 0
        return x[i] - x[i + 1]

    counts = [0] * 8
    for q, (a, b), (x, y), u, v in zip(qs, old, new, before, after, strict=True):
        direction = 1 if q.direction else -1
        truth = d.a.f.response(q, q.answer) * direction
        instruction = direction * (-1 if q.code == "ba" else 1)
        delta = (gap(q, v) - gap(q, u)) * x * y
        checks = (
            a * x > 0,
            b * y > 0,
            a * x > 0 and b * y > 0,
            x * truth > 0,
            y * instruction > 0,
            x * truth > 0 and y * instruction > 0,
            delta > 0,
            delta < 0,
        )
        counts = [i + int(t) for i, t in zip(counts, checks, strict=True)]
    return counts


def errors(a, b, part):
    import numpy as np

    x = f.transform(a[None], part)
    y = f.transform(b[None], part)
    return [
        float(np.square(a - b).sum() / f.energy(a)),
        float(np.square(x - y).sum() / f.energy(x)),
    ]


def checked(file=READY):
    data = j.c.load(file, config())
    if set(data) != set(d.ARMS):
        raise ValueError("Missing cut")
    for m in d.ARMS:
        vals = data[m]
        if len(vals["drift"]) != 3 or any(
            len(row) != 4 or any(not math.isfinite(x) or x < 0 for x in row)
            for row in vals["drift"]
        ):
            raise ValueError("Invalid residual measurement")
        if m in f.MODES and (
            len(vals["signals"]) != 2
            or any(
                len(row) != 8 or any(not 0 <= x <= N for x in row) or sum(row[-2:]) > N
                for row in vals["signals"]
            )
        ):
            raise ValueError("Invalid sign counts")
    return data


def compare():
    import numpy as np

    if READY.exists():
        return checked()
    z = stage()
    cfg = config()
    rows = {m: z.checked(m, verify=True)["rows"] for m in ORDER}
    parent = trace(z, c.BASE)
    for i, (a, start) in enumerate(sources()):
        u = slice(i * N, (i + 1) * N)
        if rows[c.BASE][u] != a.checked(c.BASE, verify=True)["rows"][
            start:
        ] or not np.array_equal(parent[u], trace(a, c.BASE)[start:]):
            raise ValueError("Independent original replay differs")
    panels = [s.study()[s.TEST], rep.x.panel().study()[s.TEST]]
    parts = [f.partitions(qs)[1] for qs in panels] + [
        tuple(ix - N for ix in f.partitions(panels[0])[3])
    ]
    w = projections()

    def states(x, k):
        return x[:, k * f.W : (k + 1) * f.W].astype(float)

    def predict(x):
        x = states(x, 46)
        return x / np.linalg.norm(x, axis=1, keepdims=True) @ w

    old = predict(parent)
    out = {}
    for m in d.ARMS:
        current = trace(z, m)
        drift = []
        for i, part in enumerate(parts):
            u = slice(i * N, (i + 1) * N)
            drift.append(
                [
                    v
                    for k in (46, 51)
                    for v in errors(states(parent[u], k), states(current[u], k), part)
                ]
            )
        out[m] = {"drift": drift}
        if m in f.MODES:
            other = m + "-pair"
            if not np.array_equal(states(current, 46), states(trace(z, other), 46)):
                raise ValueError("Pair changed its own input")
            new = predict(current)
            out[m]["signals"] = []
            for i, qs in enumerate(panels):
                u = slice(i * N, (i + 1) * N)
                out[m]["signals"].append(
                    sign_stats(qs, old[u], new[u], rows[m][u], rows[other][u])
                )
    j.c.save(READY, cfg, out, checked)
    print("Verified residuals and signs", list(out), flush=True)


def jobs():
    from campaign import Work

    z = stage()
    for m in ORDER:
        deps = [
            d.READY,
            f.TEST,
            c.trace.BUILD,
            *(a.marker(c.BASE) for a, _ in sources()),
        ]
        if m != c.BASE:
            deps.append(z.marker(c.BASE))
        if m == c.RESET:
            deps.extend(z.marker(k) for k in d.ARMS)
        yield Work(
            "scale-native-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
    yield Work(
        "scale-signs",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--scale-states"),
        (z.marker(c.RESET), p.READY, h.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            compare()
        else:
            stage().run(sys.argv[1])
