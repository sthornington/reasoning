"""Fit the intended change in residual space directly on the deployed student's inputs."""

import math
import sys
import zlib
from functools import cache
from pathlib import Path

import dense_reasoning_transport_trace as t
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

p, b, a, e = t.pack, t.b, t.analysis, t.probe.runtime
MAIN, N, digest, patch = p.MAIN, p.N, p.digest, p.patch
SCRIPT = Path(__file__)
ROOT = t.ROOT
DONE = ROOT / "fit.json"
PAIRED, NATIVE, SHAM = ARMS = ("paired", "native", "mismatch")
RIDGE = 0.10
SEED = 135702


def path(arm):
    if arm not in ARMS:
        raise ValueError("Expected transfer treatment")
    return ROOT / (arm + ".xor.z")


@cache
def config():
    t.checked()
    return {
        "driver": checksum(SCRIPT),
        "inputs": read(t.DONE)["digest"],
        "fit": p.config(),
        "previous": read(p.DONE)["digest"],
        "ridge": RIDGE,
        "arms": list(ARMS),
    }


def adjust(native, reference, delta):
    """Damped least squares toward the BF16 edit. Return the correction only."""
    import numpy as np

    if (
        native.ndim != 2
        or reference.shape != native.shape
        or delta.ndim != 2
        or delta.shape[1] != native.shape[1]
        or not all(np.isfinite(z).all() for z in (native, reference, delta))
    ):
        raise ValueError("Wrong projection data")
    x = native.astype(np.float64)
    g = x.T @ x
    g[np.diag_indices_from(g)] += RIDGE * np.maximum(g.diagonal(), 1e-12)
    correction = np.linalg.solve(g, x.T @ (reference - x))
    return (delta @ correction.T).astype(np.float32)


def proposals(native, reference, delta):
    import numpy as np

    aligned = adjust(native, reference, delta)
    # Permute the input drift between prompts, keeping the distribution of corrections.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(native))
    sham = adjust(native, native + (reference - native)[order], delta)
    magnitude = np.linalg.norm(aligned)
    if min(np.linalg.norm(sham), magnitude) <= 0:
        raise ValueError("Degenerate transfer")
    sham *= magnitude / np.linalg.norm(sham)
    return {PAIRED: delta + aligned, NATIVE: delta, SHAM: delta + sham}


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    parent = p.checked()
    if (
        set(data) != {"source", "offset", "edits"}
        or data["source"] != parent["source"]
        or data["offset"] != parent["offset"]
        or set(data["edits"]) != set(ARMS)
    ):
        raise ValueError("Unexpected coefficient transfer")
    for arm, info in data["edits"].items():
        if (
            set(info) != {"tensor", "patch", "norm", "correction", "error", "moved"}
            or info["patch"] != checksum(path(arm))
            or len(info["tensor"]) != 64
            or not 0 < info["moved"] <= p.W * t.r.ACTIVE
            or not 0 < info["norm"] < 1000
            or not 0 <= info["correction"] < 1000
            or len(info["error"]) != 3
            or not all(math.isfinite(v) and v >= 0 for v in info["error"])
        ):
            raise ValueError("Damaged edit")
    return data


def fit():
    import gguf
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    parent = p.checked()
    source = p.read_tensor("BF16")
    target = p.read_tensor(MAIN)
    if (
        digest(source.data) != p.trace.checked()["weight"]
        or digest(target.data) != parent["source"]
        or target.data_offset != parent["offset"]
    ):
        raise ValueError("Different GGUF projection")
    weights = gguf.quants.dequantize(source.data, source.tensor_type).reshape(
        p.W, t.r.WIDTH
    )
    ids, delta = p.raw_delta(p.GUIDED, weights)
    data = target.data.reshape(p.W, -1, p.q6.SIZE)
    codes, scales = p.q6.extract(data)
    step = scales[:, ids // 16]
    teacher_input = (
        (np.fromfile(p.trace.DATA, dtype="<u2").astype("<u4") << 16)
        .view("<f4")
        .reshape(-1, t.r.WIDTH)[:, ids]
    )
    native = np.fromfile(t.DATA, dtype="<f4").reshape(t.STEPS, t.r.WIDTH)[:, ids]
    # Freeze all choices before reading held-out GGUF inputs.
    updates = proposals(native, teacher_input[: t.STEPS], delta)
    sealed = {}
    for arm, proposed in updates.items():
        quant = p.q6.refine(native, proposed, step, codes[:, ids])
        new = codes.copy()
        new[:, ids] = quant
        packed = p.q6.replace(data, new)
        actual, steps = p.q6.extract(packed)
        if not np.array_equal(actual, new) or not np.array_equal(steps, scales):
            raise ValueError("Spill outside selected integer codes")
        change = (actual[:, ids] - codes[:, ids]) * step
        binary = zlib.compress((packed ^ data).tobytes(), 2)
        if (
            patch(data.tobytes(), binary) != packed.tobytes()
            or patch(packed.tobytes(), binary) != data.tobytes()
        ):
            raise ValueError("Reversal failed")
        tmp = path(arm).with_suffix(".partial")
        tmp.write_bytes(binary)
        tmp.replace(path(arm))
        sealed[arm] = (
            change,
            {
                "tensor": digest(packed),
                "patch": digest(binary),
                "norm": float(np.linalg.norm(change)),
                "correction": float(np.linalg.norm(proposed - delta)),
                "moved": int(np.count_nonzero(change)),
            },
        )
    held = a.records(t.probe.BASE)[0][:, ids]
    all_inputs = np.concatenate((native, held))
    doc = {"source": parent["source"], "offset": parent["offset"], "edits": {}}
    for arm, (change, entry) in sealed.items():
        errors = []
        start = 0
        for length in p.trace.SPLITS:
            segment = slice(start, start + length)
            errors.append(
                a.relative(
                    teacher_input[segment] @ delta.T, all_inputs[segment] @ change.T
                )
            )
            start += length
        doc["edits"][arm] = {**entry, "error": errors}
        print("Decoded effect", arm, errors, flush=True)
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return checked()


@cache
def runtime():
    unit = isolated(e)
    unit.ROOT = ROOT / "tests"
    unit.ARMS = ARMS
    unit.pack = sys.modules[__name__]
    return unit


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-transport-fit",
        DONE,
        ("bash", "run-reasoning-transport-fit"),
        (t.DONE,),
    )
    for arm in ARMS:
        for panel in e.test.PANELS:
            deps = [DONE, e.marker(e.BASE, panel), e.marker(p.GUIDED, panel)]
            if panel == e.test.OTHER:
                deps.append(runtime().marker(arm, e.test.INITIAL))
            yield Work(
                f"reasoning-transport-{arm}-{panel}",
                runtime().marker(arm, panel),
                ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm, panel),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            fit()
        else:
            _, arm, panel = sys.argv
            print("Verified GGUF transfer", runtime().run(arm, panel)["bytes"])
