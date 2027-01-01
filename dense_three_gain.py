"""Vary only the signed output of the gated layer 13 calculation."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_delivery as d
from binding_portable import checksum
from width_study import read

t, g, j = d.t, d.g, d.j
w = g.w
ROOT = d.ROOT / "gain"
SCRIPT = Path(__file__)
READY = ROOT / "weights.json"
ORIGINAL, RESET = g.ORIGINAL, g.RESET
SCALE = {
    "midpoint": 0,
    "plus4": 4,
    "minus4": -4,
    "plus16": 16,
    "minus16": -16,
    "plus64": 64,
    "minus64": -64,
}
ORDER = (ORIGINAL, *SCALE, RESET)
KEY = w.D + w.B


def path(name):
    if name not in SCALE:
        raise ValueError("Unknown physical gain")
    return ROOT / (name + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "endpoint": read(g.READY)["digest"],
        "engine": checksum(t.SCRIPT),
        "prior": g.config(),
        "native": checksum(d.SCRIPT),
    }


def combine(plus, minus, scale):
    import numpy as np

    if (
        plus.keys() != minus.keys()
        or KEY not in plus
        or any(not np.array_equal(plus[k], minus[k]) for k in plus if k != KEY)
    ):
        raise ValueError("Endpoints differ outside down projection")
    a, b = plus[KEY], minus[KEY]
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 8
        or not np.array_equal(a[:, :4], b[:, :4])
    ):
        raise ValueError("Inherited projection changed")
    x, y = a[:, 4:].astype(float), b[:, 4:].astype(float)
    center, signal = (x + y) * 0.5, (x - y) * 0.5
    if not np.linalg.norm(signal) > 0:
        raise ValueError("No measurable signed component")
    new = a.copy()
    new[:, 4:] = center + scale * signal
    if not np.isfinite(new).all():
        raise ValueError("Output overflow")
    actual = new[:, 4:].astype(float) - center
    effective = np.sum(actual * signal) / np.sum(signal**2)
    residual = np.linalg.norm(actual - scale * signal) / (
        max(1, abs(scale)) * np.linalg.norm(signal)
    )
    if not np.isfinite(residual) or residual > 0.002:
        raise ValueError("Excessive rounding drift")
    return {**plus, KEY: new}, [float(effective), float(residual)]


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    refs = doc["refs"]
    original = g.checked()["refs"][g.RAW]
    if (
        set(refs) != set(SCALE)
        or set(doc["check"]) != set(SCALE)
        or len({v["adapter"] for v in refs.values()}) != len(SCALE)
    ):
        raise ValueError("Missing gain controls")
    for name, ref in refs.items():
        scale, error = doc["check"][name]
        if (
            ref != {**original, "adapter": ref["adapter"]}
            or path(name).stat().st_size != g.path(g.RAW).stat().st_size
            or not abs(scale - SCALE[name]) <= 0.002 * max(1, abs(SCALE[name]))
            or not 0 <= error <= 0.002
            or (verify and checksum(path(name)) != ref["adapter"])
        ):
            raise ValueError("Changed gain deployment")
    return doc


def deployment(name):
    if name in (ORIGINAL, RESET):
        return g.deployment(g.ORIGINAL)
    return w.base()[0], checked()["refs"][name], (w.base()[2][0], path(name))


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    refs = g.checked(verify=True)["refs"]
    gg = bit_tensors.library()

    def load(key):
        return {
            item.name: item.data.copy()
            for item in gg.GGUFReader(str(g.path(key))).tensors
        }

    plus, minus = load(g.RAW), load(g.FLIP)
    for k, endpoint in [(1, plus), (-1, minus)]:
        if not np.array_equal(combine(plus, minus, k)[0][KEY], endpoint[KEY]):
            raise ValueError("Endpoint does not reproduce")
    doc = {"refs": {}, "check": {}}
    for name, k in SCALE.items():
        data, info = combine(plus, minus, k)
        target = path(name)
        w.pair.write(gg, target, data)
        doc["refs"][name] = {**refs[g.RAW], "adapter": checksum(target)}
        doc["check"][name] = info
        print("Verified serialized gain", name, *info, flush=True)
    g.checked(verify=True)
    j.c.save(READY, cfg, doc, lambda file: checked(file, True))


@cache
def stage():
    z = j.d.previous.isolate(t)
    z.w = SimpleNamespace(
        ORDER=ORDER,
        ORIGINAL=ORIGINAL,
        RESET=RESET,
        READY=READY,
        ROOT=ROOT,
        deployment=deployment,
    )
    z.SCRIPT = SCRIPT
    return z


def jobs():
    from campaign import Work

    yield Work(
        "three-delivery-export",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-gain"),
        (g.READY, d.trial.stage().marker(t.DIRECT, g.RESET)),
    )
    for job in stage().jobs(t.DIRECT):
        yield replace(job, key=job.key.replace("three-channel-", "three-strength-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            stage().run(*sys.argv[1:])
