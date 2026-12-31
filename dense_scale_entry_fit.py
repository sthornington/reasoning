"""Compile an activation intervention into a single extra direction at fixed storage."""

import math
from pathlib import Path

import dense_scale_entry as e
from binding_portable import checksum
from width_study import read

j, c, x = e.j, e.c, e.x
d, f, a = x.d, x.f, x.d.a
ROOT = e.ROOT / "write"
SCRIPT = Path(__file__)
READY = ROOT / "weights.json"
ZERO, MEAN, REVERSE, ANSWER = ARMS = ("zero", "work", "reverse", "answer")
EXTRA = 4 * (x.width(x.FIT) + x.f.W)
RIDGE = 0.01


def config():
    return {
        "script": checksum(SCRIPT),
        "driver": checksum(e.SCRIPT),
        "captures": [read(e.marker(m))["digest"] for m in e.ORDER],
        "source": x.deployment(e.FIT)[1],
        "layer": e.SITES[e.checked(e.SCAN)["chosen"]],
        "ridge": RIDGE,
        "rank": 8,
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown entry edit")
    return x.deployment(x.FIT)[2][0], ROOT / (m + ".gguf")


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def samples(index):
    import numpy as np

    n = e.N
    h = np.memmap(
        e.features(), dtype="<f4", mode="r", shape=(6 * n, len(e.SITES), x.width(x.FIT))
    )[:, index].astype(float)
    opens = h[: 4 * n].reshape(n, 4, -1)
    return np.concatenate([opens.transpose(1, 0, 2), h[4 * n :].reshape(2, n, -1)])


def means(index):
    import numpy as np

    size = 2 * len(e.SITES) * f.W * 8

    def load(m):
        path = e.marker(m).with_suffix(".bin")
        return np.memmap(
            path,
            dtype="<f8",
            mode="r",
            offset=path.stat().st_size - size,
            shape=(2, len(e.SITES), f.W),
        )[:, index]

    start, answer = (load(e.PARENT) - load(e.FIT)) / e.N
    if min(np.linalg.norm(v) for v in (start, answer, answer - start)) <= 0:
        raise ValueError("Missing intervention directions")
    return {MEAN: start, ZERO: np.zeros_like(start), REVERSE: -start, ANSWER: answer}


def learn(states):
    import numpy as np

    if states.ndim != 3 or len(states) != 6 or not np.isfinite(states).all():
        raise ValueError("Wrong calibration shape")
    rows = states.reshape(-1, states.shape[-1]).astype(float)
    norms = np.linalg.norm(rows, axis=1)
    if min(norms) <= 0:
        raise ValueError("Zero feature")
    labels = np.zeros(states.shape[:2])
    labels[3] = 1
    u = rows / norms[:, None]
    gram = u @ u.T
    gram.flat[:: len(gram) + 1] += RIDGE
    w = u.T @ np.linalg.solve(gram, labels.ravel() / norms)
    if not np.isfinite(w).all():
        raise ValueError("Invalid activation probe")
    return w


def names(layer):
    prefix = f"blk.{layer}.ffn_down.weight"
    return prefix + a.A, prefix + a.B


def expand(old, layer, detector, write):
    import numpy as np

    A, B = names(layer)
    if (
        old[A].shape != (4, len(detector))
        or old[B].shape != (len(write), 4)
        or a.ALPHA != 2
    ):
        raise ValueError("Different original rank")
    result = dict(old)
    left = np.pad(old[A], ((0, 4), (0, 0)))
    right = np.pad(old[B], ((0, 0), (0, 4)))
    right[:, :4] = old[B].astype(float) * 2
    # Each new factor sees the single adapter-wide alpha, divided by its own rank.
    left[4] = detector * 4
    right[:, 4] = write
    if (
        not np.array_equal(right[:, :4].astype(float) / 2, old[B])
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        raise ValueError("Unrepresentable rank extension")
    result[A], result[B] = left, right
    return result


def checked(file=READY, verify=False):
    cfg = config()
    result = j.c.load(file, cfg)
    orig = cfg["source"]
    if set(result["refs"]) != set(ARMS) or len(
        {v["adapter"] for v in result["refs"].values()}
    ) != len(ARMS):
        raise ValueError("Missing matched arms")
    for m in ARMS:
        info = result["refs"][m]
        if (
            info["parameters"] != orig["parameters"] + EXTRA
            or info["model"] != orig["model"]
            or sum(p.stat().st_size for p in files(m)) != info["bytes"]
            or info["bytes"] != orig["bytes"] + 2 * EXTRA
        ):
            raise ValueError("Different entry cost")
        if verify:
            x.r.t.a.verify(info, files(m))
    if len(result["rms"]) != 6 or any(
        v < 0 or not math.isfinite(v) for v in result["rms"]
    ):
        raise ValueError("Broken detector")
    if any(not 0 <= result["rounding"][m] < 0.002 for m in ARMS):
        raise ValueError("Large rounding change")
    return result


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    for m in e.ORDER:
        e.checked(m, verify=True)
    layer = cfg["layer"]
    index = e.SITES.index(layer)
    states = samples(index)
    v = learn(states)
    directions = means(index)
    _, src, paths = x.deployment(x.FIT)
    x.r.t.a.verify(src, paths)
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(paths[1]))
    if reader.fields["adapter.lora.alpha"].contents() != a.ALPHA:
        raise ValueError("Different base scaling")
    old = {t.name: t.data for t in reader.tensors}
    A, B = names(layer)
    rms = None
    refs, rounding = {}, {}
    for m in ARMS:
        tensors = expand(old, layer, v, directions[m])
        path = files(m)[1]
        a.write(gg, path, tensors)
        saved = {t.name: t.data for t in gg.GGUFReader(str(path)).tensors}
        if (
            sum(v.size for v in saved.values()) - sum(v.size for v in old.values())
            != EXTRA
        ):
            raise ValueError("Different parameter count")
        actual = saved[B][:, 4].astype(float)
        rounding[m] = float(
            np.linalg.norm(actual - directions[m]) / np.linalg.norm(directions[MEAN])
        )
        err = states @ (saved[A][4].astype(float) / 4)
        err[3] -= 1
        measured = np.sqrt(np.mean(err**2, axis=1)).tolist()
        if rms is not None and rms != measured:
            raise ValueError("Changed work detector")
        rms = measured
        refs[m] = {
            **src,
            "parameters": src["parameters"] + EXTRA,
            "bytes": sum(p.stat().st_size for p in files(m)),
            "adapter": checksum(path),
        }
    x.r.t.a.verify(src, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "rounding": rounding, "rms": rms},
        lambda p: checked(p, True),
    )
    print(
        "Verified down projections",
        layer,
        refs[MEAN]["bytes"],
        [round(v, 4) for v in rms],
        flush=True,
    )


def job():
    from campaign import Work

    return Work(
        "entry-write",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--entry-fit"),
        (e.marker(e.BACK),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
