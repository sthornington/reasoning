"""Cross the output basis and coefficient objectives for a deployed one-block repair."""

import math
import os
import sys

import rule_restore_parts as parts
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit = parts.fit
trace = fit.trace
MODES = ("input", "basis", "both")
ARMS = {k + "-" + m: (k, m) for k in trace.BASES for m in MODES}
RESTORED = {k + "-clear": k for k in parts.LIVE}
LIVE = tuple(k + "-both" for k in parts.LIVE)


def base(key):
    return RESTORED[key] if key in RESTORED else ARMS[key][0]


def root(k):
    return trace.root(k) / "pair"


def path(key):
    if key not in ARMS:
        raise ValueError("Invalid projection")
    return root(base(key)) / (key + ".gguf")


def marker(k):
    return root(k) / "fits.json"


def job(k):
    from campaign import Work

    return Work(
        "rule-restore-pair-" + k,
        marker(k),
        ("./torch-run", "rule_restore_pair.py", k),
        (parts.marker(k),),
    )


def config(k):
    return {
        **parts.config(k),
        "modes": list(MODES),
        "comparison": digest(read(parts.marker(k))),
        "weight": "equal target energy",
    }


def differences(values, indices):
    if (
        not indices
        or len(indices) % 2
        or indices != sorted(set(indices))
        or indices[0] < 0
        or indices[-1] >= len(values)
    ):
        raise ValueError("Unmatched pairs")
    return values[indices[1::2]] - values[indices[::2]]


def lower_bound(y, b):
    import numpy as np

    if (
        not np.isfinite(y).all()
        or not np.isfinite(b).all()
        or np.linalg.norm(y) == 0
        or np.linalg.matrix_rank(b) != b.shape[1]
    ):
        raise ValueError("Undefined span")
    q = np.linalg.qr(b, mode="reduced")[0]
    return float(np.linalg.norm(y - (y @ q) @ q.T) / np.linalg.norm(y))


def augment(x, y, w, idx):
    import numpy as np

    if len(x) != len(y) or w.shape != (len(x),) or not (w > 0).all():
        raise ValueError("Mismatched rows")
    dx = differences(x, idx)
    dy = differences(y, idx)
    energy = float(np.sum(w[idx, None] * y[idx] ** 2))
    if not 0 < np.sum(dy**2) < math.inf or not 0 < energy < math.inf:
        raise ValueError("No change to learn")
    extra = energy / np.sum(dy**2)
    penalty = fit.RIDGE * np.sum(w[:, None] * x * x) / len(x)
    return (
        np.vstack([x, dx]),
        np.vstack([y, dy]),
        np.r_[w, np.full(len(idx) // 2, extra)],
        float(penalty),
    )


def project(x, y, w, b, penalty):
    """Optimize only the coefficients in a fixed, possibly non-orthonormal span."""
    import numpy as np

    z = np.sqrt(w)[:, None] * x
    gram = z @ z.T
    gram.flat[:: len(x) + 1] += penalty
    coords = np.linalg.solve(b.T @ b, (y @ b).T).T
    return z.T @ np.linalg.solve(gram, np.sqrt(w)[:, None] * coords)


def solve(x, y, w, idx, b):
    import numpy as np

    xa, ya, wa, penalty = augment(x, y, w, idx)
    a1, b1, _ = fit.regress(xa, ya, wa, rank=b.shape[1], penalty=penalty)
    # Use the same rounded B in both deployments so rank and output span match.
    scales = np.sqrt(np.linalg.norm(b1, axis=0) / np.linalg.norm(a1, axis=0))
    new = (b1 / scales).astype(np.float16).astype(float)
    return {
        "input": (project(xa, ya, wa, b, penalty), b),
        "basis": (project(x, y, w, new, penalty), new),
        "both": (project(xa, ya, wa, new, penalty), new),
    }, float(wa[-1])


def checked(key):
    k = base(key)
    doc = read(marker(k))
    data = doc["data"]
    files = data["files"]
    original = fit.checked(k + "-phase")
    profiles = data["profiles"]
    floors = data["floor"]
    if (
        doc["config"] != config(k)
        or digest(data) != doc["digest"]
        or set(profiles) != {"phase", *MODES}
        or set(floors) != set(profiles)
        or set(files) != {k + "-" + m for m in MODES}
        or not 0 < data["weight"] < math.inf
        or len({r["sha256"] for r in (*files.values(), *original.values())}) != 6
        or profiles["phase"] != read(parts.marker(k))["data"]["profiles"]["phase"]
        or floors["phase"] != floors["input"]
        or floors["basis"] != floors["both"]
        or any(
            not 0 <= v <= min(1.000001, profiles[m]["pairs"] + 1e-7)
            for m, v in floors.items()
        )
    ):
        raise ValueError("Changed objective or error floor")
    parts.check_profiles(profiles)
    for name, rec in files.items():
        if (
            rec["bytes"] != original[k + "-phase"]["bytes"]
            or rec["parameters"] != trace.STRIDE * fit.RANK
            or path(name).stat().st_size != rec["bytes"]
            or checksum(path(name)) != rec["sha256"]
        ):
            raise ValueError("Changed adapter")
    return files


def run(k):
    os.environ["OPENBLAS_NUM_THREADS"] = "3"
    os.environ["OMP_NUM_THREADS"] = "3"
    import numpy as np
    import torch

    import down_lora

    cfg = config(k)
    parts.checked(k + "-shared")
    trace.checked(k, True)
    root(k).mkdir(parents=True, exist_ok=True)
    x, y, w, groups, opening, labels = parts.inputs(k)
    idx = [i for i, group in enumerate(groups) if group == ("logic", "opening")]
    held = [i for i, knd in zip(opening, labels, strict=True) if knd == "logic"]
    if len(idx) != 24 or len(held) != 24 or max(idx) >= min(held):
        raise ValueError("Wrong split")
    gg = fit.chain.base.bit_tensors.library()
    _, basis = parts.factors(gg, fit.path(k + "-phase"))
    interventions, weight = solve(x[: len(w)], y[: len(w)], w, idx, basis)
    dy = differences(y, held)
    files = {}
    profiles = {"phase": read(parts.marker(k))["data"]["profiles"]["phase"]}
    floor = {"phase": lower_bound(dy, basis)}
    for mode, (a, b) in interventions.items():
        key = k + "-" + mode
        pair = (torch.from_numpy(a.T.copy()).half(), torch.from_numpy(b).half())
        down_lora.export(gg, path(key), [pair], layers=[cfg["layer"]], alpha=fit.RANK)
        aa, bb = parts.factors(gg, path(key))
        if not np.array_equal(bb, b):
            raise ValueError("Different output directions")
        profiles[mode] = parts.profile(y[opening], (x[opening] @ aa) @ bb.T, labels)
        floor[mode] = lower_bound(dy, bb)
        files[key] = {
            "bytes": path(key).stat().st_size,
            "sha256": checksum(path(key)),
            "parameters": aa.size + bb.size,
        }
    data = {"files": files, "weight": weight, "profiles": profiles, "floor": floor}
    if config(k) != cfg:
        raise ValueError("Changed calibration")
    out = marker(k).with_suffix(".partial")
    write(out, {"config": cfg, "data": data, "digest": digest(data)})
    out.replace(marker(k))
    checked(k + "-both")
    print(
        "Verified",
        k,
        [(m, round(floor[m], 4), round(v["pairs"], 4)) for m, v in profiles.items()],
        flush=True,
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
