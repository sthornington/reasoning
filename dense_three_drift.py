"""Separate errors arriving from previous layers from the local approximation."""

import math
import shutil
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import dense_three_drift_trace as capture
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

f = capture.fit
g = f.g
ROOT = capture.ROOT
SCRIPT = Path(__file__)
READY = ROOT / "refit.json"
BASE, HALF, FULL, RESET = ORDER = (f.ALL, "half", "full", "restore")
GAINS = {HALF: 0.5, FULL: 1.0}
CUTS = tuple(GAINS)


def energy(a):
    import numpy as np

    return float(np.sum(a * a, dtype="d"))


def decomposition(target, local, deployed):
    import numpy as np

    if not target.shape == local.shape == deployed.shape:
        raise ValueError("Incomparable writes")
    scale = energy(target)
    if not scale > 0:
        raise ValueError("Missing intact write")
    a, b = local - target, deployed - local
    values = [
        energy(a) / scale,
        energy(b) / scale,
        2 * float(np.sum(a * b, dtype="d")) / scale,
        energy(deployed - target) / scale,
    ]
    if not all(map(math.isfinite, values)) or not math.isclose(
        sum(values[:3]), values[3], abs_tol=2e-6, rel_tol=2e-6
    ):
        raise ValueError("Write errors do not add up")
    return values


def measure(target, local, deployed, held):
    return [
        decomposition(target[idx, sl], local[idx, sl], deployed[idx, sl])
        for idx in held
        for sl in (slice(-1, None), slice(None, -1))
    ]


def config():
    return {
        "driver": checksum(SCRIPT),
        "full": g.before()[1],
        "base": f.deployment(BASE)[1],
        "intact": read(f.trace.READY)["digest"],
        "compact": read(capture.READY)["digest"],
        "fit": read(f.READY)["digest"],
        "implementation": checksum(f.SCRIPT),
        "quantizer": checksum(f.quant.o.LIB),
    }


@cache
def writer():
    z = isolated(f)
    z.ROOT, z.CUTS = ROOT, CUTS
    return z


def path(arm):
    return writer().path(arm)


def checked(file=READY, verify=False):
    doc = g.tr.j.c.load(file, config())
    _, ref, files, _ = f.deployment(BASE)
    if (
        set(doc["files"]) != set(CUTS)
        or len(doc["layers"]) != g.D
        or len({ref["model"]} | {r["model"] for r in doc["files"].values()}) != 3
        or not 0 <= doc["first"] <= 0.001
    ):
        raise ValueError("Unknown student or unexpected layer-zero change")
    for arm, r in doc["files"].items():
        if (
            r != {**ref, "model": r["model"]}
            or path(arm).stat().st_size != files[0].stat().st_size
        ):
            raise ValueError("Wrong compact model")
        if verify:
            g.tr.t.c.tr.r.t.a.verify(r, (path(arm), files[1]))
    previous = f.checked()["errors"]
    for i, layer in enumerate(doc["layers"]):
        if len(layer["terms"]) != 4 or set(layer["fit"]) != set(CUTS):
            raise ValueError("Missing diagnostics")
        for j, (a, b, c, d) in enumerate(layer["terms"]):
            if not (
                min(a, b, d) >= 0
                and all(map(math.isfinite, (a, b, c, d)))
                and math.isclose(a + b + c, d, abs_tol=2e-6, rel_tol=2e-6)
                and math.isclose(a, previous[i][BASE][j], rel_tol=1e-4, abs_tol=1e-6)
            ):
                raise ValueError("Changed local measurement")
        if any(
            len(values) != 4 or not all(math.isfinite(x) and x >= 0 for x in values)
            for values in layer["fit"].values()
        ):
            raise ValueError("Changed follow-up")
    return doc


def deployment(arm):
    n, ref, files, v = f.deployment(BASE)
    if arm in (BASE, RESET):
        return n, ref, files, v
    return n, checked()["files"][arm], (path(arm), files[1]), v


def kept(states, indices):
    import numpy as np

    return np.ascontiguousarray(states.reshape(-1, g.G, g.Q)[:, indices]).reshape(
        *states.shape[:-1], f.M
    )


def refit(lib, original, small, old, new, keep):
    import numpy as np

    def decode(t):
        if t.tensor_type.name != "Q4_K":
            raise ValueError("Expected grouped output projection")
        return lib.dequantize(t.data.reshape(g.W, -1), t.tensor_type)

    w = decode(small)
    target = (old.reshape(-1, 2 * f.M) @ decode(original).T).reshape(
        *old.shape[:-1], g.W
    )
    local = (kept(old, keep).reshape(-1, f.M) @ w.T).reshape(target.shape)
    actual = (new.reshape(-1, f.M) @ w.T).reshape(target.shape)
    train, *held = f.split()
    terms = measure(target, local, actual, held)
    delta = f.correction(
        f.rows(new, train, f.ALL), f.rows(target - actual, train, f.ALL)
    )
    scores = {}
    edits = {}
    for arm, scale in GAINS.items():
        packed = f.quant.pack(np.ascontiguousarray(w + scale * delta), kind=12)
        decoded = lib.dequantize(packed, small.tensor_type)
        if packed.nbytes != small.n_bytes or np.array_equal(decoded, w):
            raise ValueError("Missing second-stage correction")
        scores[arm] = f.errors(new, target, held, decoded)
        edits[arm] = packed
    return {"terms": terms, "fit": scores}, edits


def run():
    import numpy as np

    if READY.is_file():
        return checked(verify=True)
    cfg = config()
    _, ref, files, _ = f.deployment(BASE)
    _, full, big, _ = g.before()
    verify = g.tr.t.c.tr.r.t.a.verify
    verify(ref, files)
    verify(full, big)
    lib = g.bit_tensors.library()
    compact = lib.GGUFReader(str(files[0]))
    smaller = {t.name: t for t in compact.tensors}
    tensors = {t.name: t for t in lib.GGUFReader(str(big[0])).tensors}
    plan = g.plan_for(g.checked()["rows"], g.SELECTED)
    shape = (g.tr.N, g.D, f.trace.K + 1)
    intact = np.memmap(
        f.trace.checked(), mode="r", dtype="<f2", shape=(*shape, 2 * f.M)
    )
    deployed = np.memmap(
        capture.stage().checked(), mode="r", dtype="<f2", shape=(*shape, f.M)
    )
    start = kept(intact[:, 0], plan[0]).astype("f4")
    first = energy(start - deployed[:, 0]) / energy(start)
    print("Layer zero relative squared difference", first, flush=True)
    if not 0 <= first <= 0.001:
        raise ValueError("Check surviving groups before revising weights")
    hashes = {k: {} for k in CUTS}
    layers = []
    with ExitStack() as stack:
        handles = {}
        for arm in CUTS:
            tmp = path(arm).with_suffix(".partial")
            shutil.copyfile(files[0], tmp)
            handles[arm] = stack.enter_context(tmp.open("r+b"))
        for i, key in enumerate(f.OUTPUTS):
            t = smaller[key]
            stats, data = refit(
                lib,
                tensors[key],
                t,
                intact[:, i].astype("f4"),
                deployed[:, i].astype("f4"),
                plan[i],
            )
            layers.append(stats)
            for arm in CUTS:
                handles[arm].seek(t.data_offset)
                if handles[arm].write(memoryview(data[arm]).cast("B")) != t.n_bytes:
                    raise ValueError("Incomplete fit")
                hashes[arm][key] = f.fingerprint(data[arm])
            print(
                "Error on short final positions",
                i,
                *(round(x, 5) for x in stats["terms"][0]),
                flush=True,
            )
    models = {
        arm: {**ref, "model": writer().verify_reload(lib, compact, arm, hashes[arm])}
        for arm in CUTS
    }
    verify(ref, files)
    verify(full, big)
    g.tr.j.c.save(
        READY,
        cfg,
        {"files": models, "layers": layers, "first": first},
        lambda p: checked(p, True),
    )
    print("Reloaded response to propagated errors", len(models), flush=True)


def job():
    from campaign import Work

    return Work(
        "group-drift-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--drift-fit"),
        (capture.READY, f.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
