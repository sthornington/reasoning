"""Recover the two signed factors on the replication without any further fit."""

import sys
from functools import cache
from pathlib import Path

import dense_switch_repeat as x
from binding_portable import checksum
from skills_probe import digest
from width_study import read

a, c, j, s = x.a, x.c, x.j, x.s
p, r = a.p, a.r
SCRIPT = Path(__file__)
ROOT = x.ROOT / "states"
READY = ROOT / "factors.json"
MODES = ("muted", "positive", "negative")
ORDER = (c.BASE, *MODES, c.RESET)


@cache
def stage():
    z = j.d.previous.isolate(r)
    z.ROOT = ROOT
    z.SPLITS = (s.TEST,)
    z.ORDER = ORDER
    z.TOTAL = x.SIZE
    z.REPEATS = tuple(range(0, x.SIZE, 48))
    z.origin = x.student()
    z.s = x.panel()
    z.deployment = x.deploy
    z.READY = a.READY
    original = z.config

    def config(m):
        return {**original(m), "replication": checksum(SCRIPT)}

    z.config = config
    return z


def settings():
    return {
        "script": checksum(SCRIPT),
        "reader": read(p.READY)["digest"],
        "new": {m: read(stage().marker(m))["digest"] for m in ORDER},
        "inputs": read(x.SEAL)["digest"],
        "fit": read(r.marker(c.BASE))["digest"],
    }


def checked(file=READY):
    doc = j.c.load(file, settings())
    if len(doc["scores"]) != x.SIZE or not p.finite(doc["scores"], x.SIZE):
        raise ValueError("Incomplete projections")
    if any(not 0 <= doc["changed"][m] <= x.SIZE for m in MODES):
        raise ValueError("Bad input counts")
    return doc


def factors():
    import numpy as np

    if READY.is_file():
        return checked()
    cfg = settings()
    z = stage()
    for m in ORDER:
        z.checked(m, verify=True)
    r.checked(c.BASE, verify=True)
    record = p.checked()
    k = record["pick"]["product"]
    train = s.study()[s.TRAIN]
    y = p.labels(train, a.f.teacher.checked(s.TRAIN)["rows"])
    old = r.marker(c.BASE).with_suffix(".bin")
    fit = next(v for i, v in p.vectors(old) if i == k)[: r.N]
    w = fit.T @ p.fit(fit @ fit.T, np.arange(r.N), y)
    if digest(w.tolist()) != record["results"][str(k)]["hash"] or k != a.LAYER:
        raise ValueError("Different original projections")

    def layer(m):
        raw = np.memmap(
            z.marker(m).with_suffix(".bin"),
            mode="r",
            dtype="<f4",
            shape=(x.SIZE + len(z.REPEATS), c.trace.stride(c.W) // 4),
        )
        return raw[: x.SIZE, k * 2 * a.WIDTH : (k * 2 + 1) * a.WIDTH].astype(float)

    u = layer(c.BASE)
    changed = {m: int(np.any(layer(m) != u, axis=1).sum()) for m in MODES}
    vals = u / np.linalg.norm(u, axis=1, keepdims=True) @ w
    j.c.save(READY, cfg, {"scores": vals.tolist(), "changed": changed}, checked)
    print("Verified replication projections", len(vals), changed, flush=True)


def jobs():
    from campaign import Work

    z = stage()
    for m in ORDER:
        deps = [a.READY, x.student().marker(c.RESET), c.trace.BUILD]
        if m != c.BASE:
            deps.append(z.marker(c.BASE))
        if m == c.RESET:
            deps.extend(z.marker(k) for k in MODES)
        yield Work(
            "forms-boundary-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
    yield Work(
        "forms-boundary-factors",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-factors"),
        (z.marker(c.RESET), p.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            factors()
        else:
            stage().run(sys.argv[1])
