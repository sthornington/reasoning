"""Limit a two-channel decision write on states following legal or alternative replies."""

import math
from pathlib import Path

import dense_scale_after_impact as impact
from binding_portable import checksum
from width_study import read

a, d, c, j = impact.a, impact.d, impact.c, impact.j
f, t = d.f, a.t
ROOT = a.ROOT / "files"
SCRIPT = Path(__file__)
READY = ROOT / "exports.json"
ARMS = ("half", "finish", "other")
REBUILD = "reconstructed"


def sources():
    return (d.READY, a.stage().marker(c.BASE), a.stage().marker(c.RESET), impact.READY)


def config():
    return {
        "driver": checksum(SCRIPT),
        "base": checksum(d.SCRIPT),
        "input": [read(p)["digest"] for p in sources()],
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown treatment")
    return d.files("own")[0], ROOT / (m + ".gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    src = d.checked()["refs"]["own"]
    if (
        doc["control"] != src["adapter"]
        or set(doc["refs"]) != set(ARMS)
        or set(doc["metrics"]) != set(ARMS)
        or len({v["adapter"] for v in doc["refs"].values()} | {src["adapter"]}) != 4
    ):
        raise ValueError("Missing reference or treatment")
    for m, ref in doc["refs"].items():
        if any(ref[k] != src[k] for k in ("parameters", "bytes", "model")) or ref[
            "bytes"
        ] != sum(p.stat().st_size for p in files(m)):
            raise ValueError("Budget changed")
        if verify:
            d.t.r.t.a.verify(ref, files(m))
        vals = doc["metrics"][m]
        if (
            len(vals) != 5
            or any(not math.isfinite(k) or k < 0 for k in vals)
            or vals[0] > 0.02
            or vals[1] > 0.01
            or vals[4] != a.N
            or m == "finish"
            and vals[2] > 0.01
            or m == "other"
            and vals[3] > 0.01
        ):
            raise ValueError("Unverified correction")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def positions(raw, train):
    import numpy as np

    n = len(train)
    if raw.shape != (5 * n, train.shape[1]) or not np.array_equal(raw[:n], train):
        raise ValueError("Opening states changed")
    return raw[n : 3 * n], raw[3 * n :]


def fit(train, guard, w, legal, other):
    import numpy as np

    results = {}
    for m, extra in [(REBUILD, legal[:0]), ("finish", legal), ("other", other)]:
        negative = np.vstack((guard, extra))
        reader = d.h.adjust(train, negative, w)
        if not np.allclose(train @ reader, train @ w, atol=1e-7) or not np.allclose(
            negative @ reader, 0, atol=1e-7
        ):
            raise ValueError("Unmet calibration constraint")
        results[m] = (reader, 1.0)
    results["half"] = (results[REBUILD][0], 0.5)
    return results


def run():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    impact.checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    a.validate(c.BASE)
    a.validate(c.RESET)
    train, guard, w, rms = d.data()
    raw = d.l.normalize(impact.states(a.stage(), c.BASE, d.K))
    legal, other = positions(raw, train)
    projections = fit(train, guard, w, legal, other)
    unit = d.checked(verify=True)
    gg = bit_tensors.library()
    _, ref, paths = d.t.d.deployment(d.x.FIT)
    d.t.r.t.a.verify(ref, paths)
    pair = unit["pair"]
    old, base, scale, heads, norm = d.material(gg, paths, pair)
    expected = np.prod(train @ w, axis=1)
    value = d.a.design(heads, norm, rms, float(np.median(np.abs(expected))))
    refs = {}
    metrics = {}
    control = unit["refs"]["own"]["adapter"]
    for m in (REBUILD, *ARMS):
        reader, gain = projections[m]
        mats = d.write_pair(old, pair, base, reader, scale, value, gain)
        if m == REBUILD:
            original = gg.GGUFReader(str(d.files("own")[1]))
            if {q.name for q in original.tensors} != set(mats) or any(
                mats[q.name].tobytes() != q.data.tobytes() for q in original.tensors
            ):
                raise ValueError("Unit control failed to reproduce")
            continue
        out = files(m)[1]
        d.a.write(gg, out, mats)
        saved = {q.name: q.data for q in gg.GGUFReader(str(out)).tensors}

        def audit(history, weights=saved, strength=gain):
            return d.audit(
                weights, pair, base, scale, train, history, expected, value, strength
            )

        err, history, positive, _ = audit(guard)
        vals = [err, history, audit(legal)[1], audit(other)[1], positive]
        metrics[m] = vals
        refs[m] = {**ref, "adapter": checksum(out)}
        print("Verified correction", m, vals, flush=True)
    d.t.r.t.a.verify(ref, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "control": control, "metrics": metrics},
        lambda file: checked(file, True),
    )


def job():
    from campaign import Work

    return Work(
        "after-answer-export",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--after-fit"),
        sources(),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
