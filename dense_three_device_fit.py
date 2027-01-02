"""Fold the measured change of execution backend into the original nine action rows."""

import math
import struct
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_device_patch as patch
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
a, f, t, n = patch.a, patch.f, patch.t, patch.n
ROOT = patch.b.ROOT / "calibration"
DONE = ROOT / "weights.json"
BASE, BIAS, MATCHED, SHAM, OPPOSITE = ARMS = (
    "original",
    "mean",
    "matched",
    "permuted",
    "opposite",
)
ALPHA = 0.1
SEED = 580673


def head(d, arm):
    if d not in a.DEPTHS or arm not in ARMS:
        raise ValueError("Unsupported readout")
    return f.head(d, f.POOL) if arm == BASE else ROOT / f"{d}-{arm}.head"


def config():
    patch.source()
    f.checked(f.POOL)
    return {
        "script": checksum(SCRIPT),
        "data": checksum(patch.SCRIPT),
        "weights": read(f.marker(f.POOL))["digest"],
        "cpu": read(a.marker(a.TRAIN))["digest"],
        "gpu": read(n.marker(a.h.MODEL))["digest"],
        "seed": SEED,
        "penalty": ALPHA,
    }


def transforms(cpu, gpu):
    import numpy as np

    if (
        cpu.shape != gpu.shape
        or cpu.shape[1] != n.K
        or not np.isfinite([cpu, gpu]).all()
    ):
        raise ValueError("Inconsistent training scores")
    identity = np.eye(n.K)
    center = identity - 1.0 / n.K
    delta = (cpu - gpu) @ center
    y = delta.mean(0)
    x = gpu.mean(0)
    z = (gpu - x) @ center
    inv = np.linalg.solve(z.T @ z + ALPHA * identity, z.T)

    def fitted(diff):
        correction = center @ (inv @ (diff - y))
        return correction, y - x @ correction

    m, c = fitted(delta)
    control, bias = fitted(np.random.default_rng(SEED).permutation(delta))
    return {
        BASE: (identity, np.zeros(n.K)),
        BIAS: (identity, y),
        MATCHED: (identity + m, c),
        SHAM: (identity + control, bias),
        OPPOSITE: (identity - m, -c),
    }


def fold(weights, mapping):
    import numpy as np

    linear, bias = mapping
    target = linear.T @ weights
    target[:, -1] += bias
    rounded = target.astype("<f4")
    residual = rounded.astype(float) - target
    bounds = np.linalg.norm(residual[:, :-1], axis=1) + abs(residual[:, -1]) + 1e-8
    if not np.isfinite(rounded).all() or max(bounds) > 0.001:
        raise ValueError("Excessive rounding")
    return rounded, bounds


def scores(x, w):
    return x @ w[:, :-1].T + w[:, -1]


def compute(d):
    import numpy as np

    gpu = patch.source()[1]
    raw = np.memmap(gpu, mode="r", dtype="<f4", shape=(384, n.SITES, n.D))
    host = a.states(a.TRAIN, d)
    device = a.previous.fit.f.normalize(raw[:, d - 1])
    w = f.weights(d, f.POOL)
    cpu, base = scores(host, w), scores(device, w)
    out = {}
    for arm, (transform, bias) in transforms(cpu, base).items():
        rounded, bounds = fold(w, (transform, bias))
        pred = base @ transform + bias
        actual = scores(device, rounded.astype(float))
        if not np.all(abs(actual - pred) <= bounds):
            raise ValueError("Stored correction exceeded bound")
        agree = int((actual.argmax(1) == cpu.argmax(1)).sum())
        out[arm] = (
            f.c.prior.pack(d - 1, rounded),
            [transform.tolist(), bias.tolist(), bounds.tolist(), agree],
        )
    if not np.allclose(
        np.asarray(out[MATCHED][1][0]) + np.asarray(out[OPPOSITE][1][0]),
        2 * np.eye(n.K),
    ):
        raise ValueError("Not a symmetric perturbation")
    return out


def transform(scores_, entry):
    mat, bias, _, _ = entry
    if len(scores_) != n.K:
        raise ValueError("Invalid scores")
    return tuple(
        math.fsum(v * x for v, x in zip(scores_, column, strict=True)) + offset
        for column, offset in zip(zip(*mat, strict=True), bias, strict=True)
    )


def certified(y, bounds):
    if (
        len(bounds) != n.K
        or len(y) != n.K
        or any(v < 0 or not math.isfinite(v) for v in bounds)
    ):
        raise ValueError("Invalid approximation interval")
    top = max(range(n.K), key=y.__getitem__)
    return all(
        y[top] - bounds[top] > x + b
        for i, (x, b) in enumerate(zip(y, bounds, strict=True))
        if i != top
    )


@cache
def checked(file=None):
    data = n.STORE.load(file or DONE, config())
    if set(data) != {head(d, arm).name for d in a.DEPTHS for arm in ARMS}:
        raise ValueError("Incomplete calibration")
    for d in a.DEPTHS:
        for arm in ARMS:
            path = head(d, arm)
            sha, entry = data[path.name]
            matrix, bias, bound, k = entry
            if (
                checksum(path) != sha
                or path.stat().st_size != n.HEAD
                or struct.unpack_from("<i", path.read_bytes())[0] != d - 1
                or not 0 <= k <= 384
                or len(matrix) != n.K
                or not all(len(r) == n.K for r in matrix)
                or len(bound) != n.K
                or max(bound) > 0.001
                or min(bound) < 0
                or len(bias) != n.K
                or not all(
                    math.isfinite(x) for row in [*matrix, bias, bound] for x in row
                )
            ):
                raise ValueError("Malformed calibration")
    return data


def entry(d, arm):
    return checked()[head(d, arm).name][1]


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    manifest = {}
    ROOT.mkdir(exist_ok=True, parents=True)
    for d in a.DEPTHS:
        output = compute(d)
        if output != compute(d):
            raise ValueError("Unstable weight edit")
        for arm, (raw, info) in output.items():
            path = head(d, arm)
            if arm != BASE:
                path.write_bytes(raw)
            if path.read_bytes() != raw:
                raise ValueError("Readback failed")
            manifest[path.name] = [checksum(path), info]
        print(
            "Verified backend calibration",
            d,
            [v[1][-1] for v in output.values()],
            flush=True,
        )
    n.STORE.save(DONE, cfg, manifest, checked)


def job():
    base = list(f.jobs())[-1]
    return replace(
        base,
        key="portable-device-calibration",
        marker=DONE,
        command=(*base.command[:-2], SCRIPT.name),
        requires=(f.marker(f.POOL), n.marker(a.h.MODEL)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
