"""Restore the RMS of the delivered scalar using only held-apart calibration states."""

import math
import struct
from pathlib import Path

import dense_three_boundary_cases as cases
from binding_portable import checksum
from width_study import read

prior, t, ROOT = cases.prior, cases.t, cases.ROOT
fit = prior.fit
SCRIPT = Path(__file__)
READY = ROOT / "gain.json"
HEAD = ROOT / "gain.head"
VECTOR = t.b.VECTOR
BASE, CENTER, MIRROR, LOUD, RESCALE, RESET = ORDER = (
    fit.BASE,
    fit.EDIT,
    fit.MIRROR,
    "strong",
    "rescaled",
    fit.RESET,
)


def adapter(arm):
    if arm not in ORDER:
        raise ValueError("Unknown adapter")
    return {LOUD: BASE, RESCALE: CENTER}.get(arm, arm)


def head(arm):
    adapter(arm)
    return HEAD if arm in (LOUD, RESCALE) else prior.HEAD


def scale(src, ratio):
    if not 0 < ratio < 100 or len(src) <= VECTOR.size:
        raise ValueError("Invalid scale or head")
    v = VECTOR.unpack_from(src)
    if not all(math.isfinite(x) for x in v[4:]) or not any(v[4:]):
        raise ValueError("Bad vector")
    return VECTOR.pack(*v[:4], *(q * ratio for q in v[4:])) + src[VECTOR.size :]


def config():
    return {
        "script": checksum(SCRIPT),
        "fit": read(fit.READY)["digest"],
        "calibration": read(fit.trace.READY)["digest"],
        "head": prior.spec(BASE)["head"],
    }


def calibrate():
    """Apply the actual half-precision row differences locally at the four gates."""
    payload = fit.trace.checked().read_bytes()
    offset = fit.checked()["offset"]
    width = fit.w.W
    unpack = struct.Struct(f"<{width}e")
    a, b = (fit.deployment(arm)[2][1].read_bytes() for arm in (BASE, CENTER))
    rows = []
    for j in range(4):
        pos = offset + j * unpack.size
        old, new = unpack.unpack_from(a, pos), unpack.unpack_from(b, pos)
        rows.append([(v - u) / 2 for u, v in zip(old, new, strict=True)])
    entry = struct.Struct(f"<{width + 12}f")
    if entry.size != fit.trace.STRIDE:
        raise ValueError("Changed capture format")
    natural, adjusted = [], []
    for i in range(fit.trace.N):
        values = entry.unpack_from(payload, entry.size * i)
        x = values[:width]
        gate, active = values[-8:-4], values[-4:]
        before = sum(active[:2]) - sum(active[2:])
        after = before
        for j, g in enumerate(gate):
            delta = math.fsum(map(float.__mul__, x, rows[j]))
            after += (1 if j < 2 else -1) * g / (1 + math.exp(-g)) * delta
        natural.append(before)
        adjusted.append(after)
    return [
        math.sqrt(math.fsum(x * x for x in v) / len(v)) for v in (natural, adjusted)
    ]


def checked(file=READY):
    doc = t.j.c.load(file, config())
    a, b = doc["rms"]
    if (
        not 0 < b < a < 100
        or doc["ratio"] != a / b
        or checksum(HEAD) != doc["sha"]
        or HEAD.read_bytes() != scale(prior.HEAD.read_bytes(), a / b)
    ):
        raise ValueError("Wrong RMS-matched readout")
    return doc


def run():
    if READY.is_file():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    a, b = calibrate()
    HEAD.write_bytes(scale(prior.HEAD.read_bytes(), a / b))
    doc = {"sha": checksum(HEAD), "rms": [a, b], "ratio": a / b}
    t.j.c.save(READY, cfg, doc, checked)
    print("Verified calibration RMS and gain", a, b, a / b, flush=True)


def job():
    from campaign import Work

    return Work(
        "reason-boundary-gain",
        READY,
        ("python3", "-B", SCRIPT.name),
        (fit.READY, fit.trace.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
