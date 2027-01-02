"""Measure residual transport and teacher preferences with or without donor inputs."""

import math
from functools import cache
from pathlib import Path

import dense_reasoning_swap as probe
from binding_portable import checksum
from width_study import read

b, r, e = probe.b, probe.r, probe.runtime
pack = e.pack
SCRIPT = Path(__file__)
DONE = probe.root / "effects.json"
PANELS = (r.VERIFY, r.REPEAT)
MODES = ("native", "same", "opposite")


@cache
def config():
    probe.checked()
    return {
        "analysis": checksum(SCRIPT),
        "trace": read(probe.DONE)["digest"],
        "arms": list(probe.ARMS),
        "order": list(MODES),
        "probes": list(PANELS),
    }


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if set(data) != set(PANELS):
        raise ValueError("Missing diagnostic set")
    for doc in data.values():
        if (
            set(doc) != {"errors", "choices"}
            or set(doc["choices"]) != set(MODES)
            or len(doc["errors"]) != 5
            or not all(math.isfinite(v) and v >= 0 for v in doc["errors"])
        ):
            raise ValueError("Unverified errors")
        for item in doc["choices"].values():
            if (
                len(item) != 9
                or not all(math.isfinite(v) for v in item)
                or not all(
                    type(v) is int and 0 <= v <= n
                    for v, n in zip(item[3:], (24, 48, 48, 24, 24, 48), strict=True)
                )
            ):
                raise ValueError("Invalid preference totals")
    return data


def relative(ref, measured):
    import numpy as np

    if (
        ref.shape != measured.shape
        or not np.isfinite(measured).all()
        or not np.linalg.norm(ref) > 0
    ):
        raise ValueError("Invalid reference signal")
    return float(np.linalg.norm(measured - ref) / np.linalg.norm(ref))


def summarize(before, after):

    if before.shape != (48, 4) or after.shape != before.shape:
        raise ValueError("Expected 24 matched choices")
    margins = [v[:, 2].reshape(-1, 2).mean(1) for v in (before, after)]
    shift = margins[1] - margins[0]
    counts = [int(z[:, 1].sum()) for z in (before, after)]
    pairs = [int(z[:, 1].reshape(-1, 2).all(1).sum()) for z in (before, after)]
    return [
        *(float(v.mean()) for v in (*margins, shift)),
        int((shift > 0).sum()),
        *counts,
        *pairs,
        int((before[:, 0] != after[:, 0]).sum()),
    ]


def records(key):
    import numpy as np

    raw = np.fromfile(probe.file(key), dtype="<f4").reshape(probe.ROWS, probe.COUNT)
    features = raw[:, : r.WIDTH]
    y = raw[:, r.WIDTH :].reshape(len(raw), len(MODES), probe.DIM + 4)
    activations, stats = y[:, :, : probe.DIM], y[:, :, probe.DIM :]
    if (
        not np.isfinite(raw).all()
        or not np.isin(stats[:, :, 1], [0.0, 1.0]).all()
        or not np.all((stats[:, :, 0] >= 0) & (stats[:, :, 0] < 131072))
        or not np.array_equal(
            stats[:, :, 1].astype(bool),
            stats[:, :, 0] == np.array([v[1] for v in probe.ids.checked()])[:, None],
        )
    ):
        raise ValueError("Invalid runtime probes")
    return features, activations, stats


def run():
    import gguf
    import numpy as np

    if DONE.exists():
        return checked()
    cfg = config()
    raw = pack.read_tensor("BF16")
    if pack.digest(raw.data) != pack.trace.checked()["weight"]:
        raise ValueError("Changed BF16 source")
    weights = gguf.quants.dequantize(raw.data, raw.tensor_type).reshape(
        probe.DIM, r.WIDTH
    )
    ids, delta = pack.raw_delta(pack.GUIDED, weights)
    bf = (
        (np.fromfile(pack.trace.DATA, dtype="<u2").astype("<u4") << 16)
        .view("<f4")
        .reshape(-1, r.WIDTH)[-probe.ROWS :]
    )
    x, h, stats = records(probe.BASE)
    check, hm, after = records(probe.GUIDED)
    if not np.array_equal(x, check):
        raise ValueError("Changed upstream vectors")
    data = {}
    for index, name in enumerate(PANELS):
        s = slice(48 * index, 48 * (index + 1))
        intended = bf[s][:, ids] @ delta.T
        local = x[s][:, ids] @ delta.T
        impact = hm[s] - h[s]
        errors = [
            relative(bf[s], x[s]),
            relative(intended, local),
            relative(intended, impact[:, 0]),
            relative(local, impact[:, 0]),
            relative(intended, impact[:, 1]),
        ]
        data[name] = {
            "errors": errors,
            "choices": {
                k: summarize(stats[s, j], after[s, j]) for j, k in enumerate(MODES)
            },
        }
        print("Verified", name, errors, flush=True)
    b.ref.STORE.save(DONE, cfg, data, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-swap-analysis",
        DONE,
        ("bash", "run-reasoning-swap-analysis"),
        (probe.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
