"""Separate placement, gate saturation and structural diversity in a fixed-size edit."""

import math
import sys
from pathlib import Path

import dense_count_cross_trial as prior
import dense_count_structures as panel
from binding_portable import checksum
from width_study import read

f, p, c = prior.fit, prior.p, prior.c
SCRIPT = Path(__file__)
BASE, RESTORE = prior.BEFORE, prior.RESET
DAMP, PEAK_CUT, PEAK, BOTH, RICH, ANSWER = ARMS = (
    "damped",
    "peak-cut",
    "peak",
    "both",
    "diverse",
    "direct",
)
REUSE = (f.COUNT, f.SILENT)
ORDER = (BASE, *REUSE, *ARMS, RESTORE)


def root(a):
    if a not in panel.h.PARENTS:
        raise ValueError("Unknown file")
    return panel.ROOT / a


def marker(a, m):
    if m not in ORDER:
        raise ValueError("Unknown test")
    return root(a) / (m + ".json")


def learned(a):
    return root(a) / "learned.json"


def adapter(a, m):
    if m not in ARMS:
        raise ValueError("Wrong adapter")
    return marker(a, m).with_suffix(".gguf")


def spec(a):
    return {
        "study": checksum(SCRIPT),
        "layout": a,
        "source": prior.config(a, BASE),
        "panel": read(panel.READY)["digest"],
        "definition": panel.config(),
        "calibration": f.config(a),
    }


def fit_spec(a):
    return {
        **spec(a),
        "baseline": read(marker(a, BASE))["digest"],
        "slots": read(f.marker(a))["digest"],
    }


def fitted(a, file=None, verify=False):
    data = c.load(file or learned(a), fit_spec(a))
    slots = data["peak"]
    if (
        len(slots) != f.N
        or len({j // 256 for j in slots}) != f.N
        or not all(0 <= j < f.HIDDEN for j in slots)
        or set(data["edits"]) != set(ARMS)
    ):
        raise ValueError("Wrong arms or groups")
    expected = f.checked(a)["saved"][f.COUNT]
    for m, r in data["edits"].items():
        path = adapter(a, m)
        if (
            not math.isfinite(r["error"])
            or path.stat().st_size != expected["adapter"]
            or (verify and checksum(path) != r["hash"])
        ):
            raise ValueError("Changed learned file")
    return data


def deploy(a, m, verify=False):
    marker(a, m)
    if m not in ARMS:
        return prior.deploy(a, m, verify=verify)
    paths, ids, n, size = prior.deploy(a, f.COUNT)
    data = fitted(a)["edits"][m]
    paths = (paths[0], adapter(a, m))
    ids = [ids[0], data["hash"]]
    if verify and [checksum(z) for z in paths] != ids:
        raise ValueError("Unverified weights")
    return paths, ids, n, size


def config(a, m):
    _, ids, n, size = deploy(a, m)
    return {
        **spec(a),
        "arm": m,
        "files": ids,
        "parameters": n,
        "bytes": size,
        "writer": read(learned(a))["digest"] if m in ARMS else None,
    }


def checked(a, m, file=None, verify=False):
    dest = marker(a, m)
    data = c.load(file or dest, config(a, m))
    raw = dest.with_suffix(".bin")
    if (
        raw.stat().st_size != (p.N + len(p.REPLAYS)) * p.stride(a)
        or len(data["rows"]) != p.N
        or not 0 < data["seconds"] < 86400
    ):
        raise ValueError("Incomplete evidence")
    if verify and (checksum(raw) != data["trace"] or p.decode(raw, a) != data["rows"]):
        raise ValueError("Changed scores")
    if (
        m in (BASE, *REUSE)
        and data["rows"][-256:] != prior.checked(a, m)["rows"][-256:]
    ):
        raise ValueError("Original checks did not repeat")
    if m == RESTORE:
        original = checked(a, BASE)
        if (data["trace"], data["rows"]) != (original["trace"], original["rows"]):
            raise ValueError("Reload failed")
    return data


def peak_slots(acts, out):
    import numpy as np

    # Existing selector sorts the mean squared norm. Pass the maximum as a single row.
    return f.select(np.max(np.abs(acts), axis=0, keepdims=True), out)


def damp(weights):
    import numpy as np

    g, u, w = weights
    if len(g) != 12 or not np.array_equal(u[:4], u[4:8]):
        raise ValueError("Expected paired counts")
    g, u = g.copy(), u.copy()
    g[:4] -= 0.75 * u[:4]
    g[4:8] += 0.75 * u[4:8]
    u[:8] *= 4
    return g, u, w


def rich_calibration(a, z):
    import numpy as np

    # Bound the calibration view to the prefix before held-out prompts start.
    raw = np.memmap(
        marker(a, BASE).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(384, p.stride(a) // 4),
    )
    values = raw[:, 50 * f.WIDTH : 52 * f.WIDTH].astype(float)
    pre, end = np.split(values, 2, axis=1)
    return np.vstack((pre / f.rms(pre), z[384:])), end


def rich_design(z, end, gain, letters, acts, directions, errors):
    import numpy as np

    targets = (errors == 0).astype(float) - 0.25
    if errors.shape != (384, 4) or not np.all(targets.sum(axis=1) == 0):
        raise ValueError("Wrong key")
    before = (end - acts[:384] @ directions.T) @ letters.T
    norm = float(np.median(f.rms(end)))
    bias = (before.mean(1, keepdims=True) - before) / norm
    count, answer, offset = np.split(
        f.ridge(z[:384], np.hstack((errors, targets, bias))), 3
    )
    indicator = f.ridge(z, np.where(np.arange(len(z))[:, None] < 384, 6.0, -10.0))[0]
    common = np.tile(indicator, (4, 1))
    dual = letters.T @ np.linalg.inv(letters @ letters.T)
    dual -= dual.mean(1, keepdims=True)
    out = dual / f.silu(6.0)
    return {
        RICH: damp(
            (
                np.vstack([common + count, common - count, common]) / gain,
                np.vstack([count, count, offset]) / gain,
                norm * np.hstack([-3 * dual, 3 * dual, out]),
            )
        ),
        ANSWER: (
            np.vstack([common] * 3) / gain,
            np.vstack([answer, answer, offset]) / gain,
            norm * np.hstack([3 * out, 3 * out, out]),
        ),
    }


def write(gg, a, m, base, old, slots, weights):
    matrices = old.copy()
    names = (f.GATE, f.UP, f.DOWN)
    for name, desired in zip(names, weights, strict=True):
        matrices.update(f.edit(name, base[name], old, slots, desired))
    dest = adapter(a, m)
    f.save_adapter(gg, dest, matrices, len(matrices))
    loaded = {r.name: r.data for r in gg.GGUFReader(str(dest)).tensors}
    error = max(
        f.verify_delta(base, old, loaded, k, slots, desired)
        for k, desired in zip(names, weights, strict=True)
    )
    added = sum(v.size for v in loaded.values()) - sum(v.size for v in old.values())
    if added != f.checked(a)["saved"][f.COUNT]["parameters"]:
        raise ValueError("Cost changed")
    return {"hash": checksum(dest), "error": error}


def fit(a):
    import numpy as np

    import bit_tensors

    if learned(a).exists():
        return fitted(a, verify=True)
    checked(a, BASE, verify=True)
    cfg = fit_spec(a)
    gg = bit_tensors.library()
    z, end = f.calibration(a)
    gain, w, base, old = f.base_weights(gg, a)
    G, U, out = [f.original(base, old, k) for k in (f.GATE, f.UP, f.DOWN)]

    def activity(x):
        h = (x * gain).astype("f")
        return f.silu(h @ G.T) * (h @ U.T)

    acts = activity(z)
    first = f.checked(a, verify=True)["slots"]
    if f.select(acts, out) != first:
        raise ValueError("Changed original placement")
    peak = peak_slots(acts, out)

    def original(k):
        return f.design(z, end, gain, w, acts[:, k], out[:, k])

    selected = original(peak)
    rich, last = rich_calibration(a, z)
    errors = np.array([s for _, s in panel.cases()[:384]], float) - 1
    weights = {
        DAMP: damp(original(first)[f.COUNT]),
        PEAK_CUT: selected[f.SILENT],
        PEAK: selected[f.COUNT],
        BOTH: damp(selected[f.COUNT]),
        **rich_design(
            rich, last, gain, w, activity(rich)[:, peak], out[:, peak], errors
        ),
    }
    edits = {}
    for m in ARMS:
        edits[m] = write(gg, a, m, base, old, first if m == DAMP else peak, weights[m])
        print("Verified at fixed cost", a, m, edits[m]["error"], flush=True)
    p.deployment(a, verify=True)
    c.save(
        learned(a), cfg, {"peak": peak, "edits": edits}, lambda v: fitted(a, v, True)
    )


def run(a, m):
    dest = marker(a, m)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return checked(a, m, verify=True)
    cfg = config(a, m)
    paths = deploy(a, m, verify=True)[0]
    seq = panel.inputs()
    tmp, seconds = prior.execute(
        a, paths, seq + [seq[i] for i in p.REPLAYS], p.exe(a), dest
    )
    data = {"rows": p.decode(tmp, a), "trace": checksum(tmp), "seconds": seconds}
    deploy(a, m, verify=True)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(dest, cfg, data, lambda v: checked(a, m, v, True))
    print("Verified new structures", a, m, flush=True)


def jobs(a):
    from campaign import Work

    local = ("flock", ".local/action-fit.lock", "./run-block-cut")
    gpu = c.d.job().command[:-2]
    if a == panel.h.PARENTS[0]:
        yield Work(
            "structure-inputs",
            panel.READY,
            (*local, "--count-structures"),
            (panel.h.READY,),
        )
    prev = prior.marker(a, RESTORE)
    for m in ORDER:
        if m == f.COUNT:
            yield Work(
                "structure-fit-" + a,
                learned(a),
                (*local, "--count-selectivity", a, "fit"),
                (prev, f.marker(a), panel.READY),
            )
            prev = learned(a)
        yield Work(
            "structure-" + a + "-" + m,
            marker(a, m),
            (*gpu, SCRIPT.name, a, m),
            (prev, panel.READY, p.BUILD),
        )
        prev = marker(a, m)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[2] == "fit":
            fit(sys.argv[1])
        else:
            run(*sys.argv[1:])
