"""Suppress the layer-23 factors on past guard histories while holding training responses fixed."""

import math
from pathlib import Path

import dense_switch_pair as a
from binding_portable import checksum
from width_study import read

s, p, r, j, c = a.s, a.p, a.r, a.j, a.c
SCRIPT = Path(__file__)
ROOT = a.ROOT / "quiet"
READY = ROOT / "export.json"
MODES = ("full", "quarter", "guarded", "guard-quarter")
CUTOFF = 1e-10


def config():
    return {
        "script": checksum(SCRIPT),
        "pair": read(a.READY)["digest"],
        "training": read(r.marker(c.BASE))["digest"],
        "guards": read(c.marker(c.BASE))["digest"],
        "cutoff": CUTOFF,
    }


def path(m):
    if m not in MODES:
        raise ValueError("Unknown quiet arm")
    return ROOT / (m + ".gguf")


def adjust(x, z, w):
    import numpy as np

    rows = np.vstack((x, z))
    target = np.vstack((np.zeros((len(x), w.shape[1])), -z @ w))
    delta = np.linalg.lstsq(rows, target, rcond=CUTOFF)[0]
    if not np.isfinite(delta).all() or np.max(np.abs(rows @ delta - target)) > 1e-7:
        raise ValueError("Unable to satisfy the constraints")
    return w + delta


def states():
    import numpy as np

    k = a.LAYER
    x = next(y for h, y in p.vectors(r.marker(c.BASE).with_suffix(".bin")) if h == k)[
        : r.N
    ]
    data = np.memmap(
        c.marker(c.BASE).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(c.SIZE + len(c.REPEAT), c.trace.stride(c.W) // 4),
    )
    rows = np.r_[0 : c.s.N, 2 * c.s.N : c.SIZE]
    if len(rows) != 160 or len(x) != 288:
        raise ValueError("Different development sets")
    z = data[rows, k * 2 * a.WIDTH : (k * 2 + 1) * a.WIDTH].astype(float)
    return x, z / np.linalg.norm(z, axis=1, keepdims=True)


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    source = a.checked()
    ref = source["refs"]["positive"]
    if (
        doc["refs"]["full"] != ref
        or set(doc["refs"]) != set(MODES)
        or doc["pair"] != source["pair"]
        or len({v["adapter"] for v in doc["refs"].values()}) != 4
    ):
        raise ValueError("Lost control or changed cost")
    for m, info in doc["refs"].items():
        if (
            any(info[k] != ref[k] for k in ("parameters", "bytes", "model"))
            or path(m).stat().st_size != a.adapter("positive").stat().st_size
            or verify
            and checksum(path(m)) != info["adapter"]
        ):
            raise ValueError("Unexpected adapter")
    for values in doc["effects"].values():
        if len(values) != 5 or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Invalid state check")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return r.deployment(c.BASE)
    return c.W, checked()["refs"][m], (r.model(c.BASE), path(m))


def variant(gg, files, x, z, guard):
    import numpy as np

    b = j.d.previous.isolate(a)
    keys = MODES[2:] if guard else MODES[:2]
    b.MODES = dict(zip(keys, (1.0, 0.25), strict=True))
    b.adapter = path
    scale = np.sqrt(a.WIDTH) * next(
        t for t in gg.GGUFReader(str(files[0])).tensors if t.name == a.NORM
    ).data.ravel().astype(float)
    effects = {}

    def restrict(old, pair, gate, up, down, g, u, value, sign):
        w = np.column_stack((g, u)) * scale[:, None]
        new = adjust(x, z, w) if guard else w
        first, second = (new / scale[:, None]).T
        mats = a.restrict(old, pair, gate, up, down, first, second, value * sign, 1)

        def actual(name, prior):
            return prior + mats[name + a.B][pair].astype(float) @ mats[
                name + a.A
            ].astype(float)

        left, right = actual(a.GATE, gate), actual(a.UP, up)

        def product(states):
            t = states * scale
            h = t @ left.T
            y = h / (1 + np.exp(-np.clip(h, -100, 100))) * (t @ right.T)
            return y[:, 0] - y[:, 1]

        ideal = np.prod(x @ w, axis=1)
        err = product(x) - ideal
        effects[keys[0 if sign == 1 else 1]] = [
            float(np.linalg.norm(new) / np.linalg.norm(w)),
            float(np.max(np.abs(x @ (new - w)))),
            float(np.max(np.abs(z @ new))),
            float(np.linalg.norm(err) / np.linalg.norm(ideal)),
            float(np.max(np.abs(product(z)))),
        ]
        return mats

    b.restrict = restrict
    output = b.compute(gg, *files)
    if output["pair"] != a.checked()["pair"] or set(effects) != set(keys):
        raise ValueError("Different channel choice")
    print("Verified guard constraints", effects, flush=True)
    return output["refs"], effects


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = bit_tensors.library()
    original = a.checked(verify=True)
    r.checked(c.BASE, verify=True)
    c.checked(c.BASE, verify=True)
    _, ref, files = r.deployment(c.BASE)
    r.t.a.verify(ref, files)
    x, z = states()
    data = {"pair": original["pair"], "effects": {}, "refs": {}}
    for guard in (False, True):
        arm, errors = variant(gg, files, x, z, guard)
        data["effects"].update(errors)
        data["refs"].update(arm)
    r.t.a.verify(ref, files)
    j.c.save(READY, cfg, data, lambda f: checked(f, True))


def job():
    from campaign import Work

    return Work(
        "forms-quiet-export",
        READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--forms-quiet"),
        (a.READY, c.marker(c.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
