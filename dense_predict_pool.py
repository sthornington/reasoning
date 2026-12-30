"""Compare single-question teacher prediction from several projected layer inputs."""

import math
from pathlib import Path
from statistics import mean

import dense_predict_check as check
from binding_portable import checksum
from width_study import read

m, f, t, net, study = check.m, check.f, check.t, check.net, check.study
DONE = m.ROOT / "multiple.json"
SETS = {
    "layer20": (20,),
    "layer23": (23,),
    "three": (20, 23, 25),
    "last8": tuple(range(18, 26)),
    "all26": tuple(range(26)),
}
REFERENCE = ("layer20", "layer23")


def config():
    return {
        "script": checksum(Path(__file__)),
        "layers": {k: list(v) for k, v in SETS.items()},
        "screen": read(m.DONE)["digest"],
        "checks": read(check.DONE)["digest"],
        "preparation": check.setup(),
    }


def predict(grams, train, query, target):
    """Compute both predictors in sample space with no dependence on query norms."""
    import numpy as np

    if (
        grams.ndim != 3
        or not len(grams)
        or grams.shape[2] != len(target)
        or grams.shape[1] < grams.shape[2]
        or not len(train)
        or not len(query)
        or set(train).intersection(query)
        or not np.isfinite(grams).all()
    ):
        raise ValueError("Invalid kernel split")
    kernel = grams[:, train][:, :, train]
    scale = np.trace(kernel, axis1=1, axis2=2) / len(train)
    if np.min(scale) <= 1e-18:
        raise ValueError("Empty projected layer")
    normalized = grams / scale[:, None, None]
    actual = target[train]

    def solve(gram):
        system = gram[train][:, train] + f.p.RIDGE * np.eye(len(train))
        return gram[query][:, train] @ np.linalg.solve(system, actual)

    solo = [solve(gram) for gram in normalized]
    combined = {k: solo[v[0]] for k, v in SETS.items() if len(v) == 1}
    for name, idx in SETS.items():
        if len(idx) > 1:
            combined[name + " mean"] = np.mean([solo[i] for i in idx], axis=0)
            combined[name + " joint"] = solve(normalized[list(idx)].mean(axis=0))
    return combined


def score(values):
    return (mean(values["omitted"]), values[t.A][-1], values[t.B][-1])


def passing(data):
    limits = [
        min(1.0, *vals)
        for vals in zip(*(score(data[k]) for k in REFERENCE), strict=True)
    ]
    return [
        k
        for k, z in data.items()
        if k not in REFERENCE
        and all(u < v for u, v in zip(score(z), limits, strict=True))
    ]


def checked(file=DONE):
    results = study.load(file, config())
    screen = m.checked()
    expected = set(REFERENCE) | {
        k + " " + mode
        for k, layers in SETS.items()
        if len(layers) > 1
        for mode in ("mean", "joint")
    }
    if set(results) != expected:
        raise ValueError("Missing predictor")
    for key, values in results.items():
        folds = values["omitted"]
        if len(folds) != 4 or not all(0 <= z < 1e12 for z in folds):
            raise ValueError("Incomplete holdouts")
        if key in REFERENCE:
            earlier = screen["rows"][m.METHODS.index((SETS[key][0], m.RAW))][2]
            if any(
                not math.isclose(a, b, abs_tol=1e-6)
                for a, b in zip(folds, earlier, strict=True)
            ):
                raise ValueError("Different earlier rank")
        for name in (t.A, t.B, t.NULL):
            z = values[name]
            if (
                len(z) != 9
                or not all(map(math.isfinite, z))
                or z[-1] < 0
                or not math.isclose(sum(z[:4]), 1.0, abs_tol=1e-6)
                or not math.isclose(
                    z[-1], 1 + z[7] ** 2 - 2 * z[7] * z[6], abs_tol=1e-7
                )
            ):
                raise ValueError("Invalid held-out measure")
    return results


def run():
    if DONE.exists():
        return checked()
    import numpy as np

    cfg = config()
    check.checked()
    check.d.captured()
    t.complete()
    train, coords, _, labels = m.training()
    target = m.expand(coords)
    panels = t.panels()
    n = len(train)
    total = sum(map(len, panels.values()))
    captured = np.memmap(
        check.d.TRACE, dtype="<f4", mode="r", shape=(total, net.stride(f.BASE))
    )
    grams = []
    for layer in range(net.DEPTH):
        raw = m.features(captured, layer)
        if not np.array_equal(raw[:n], m.features(train, layer)):
            raise ValueError("Training features changed")
        guard = f.p.t.fit.feature(study.GUARD, layer)
        z = m.design(raw, guard, m.RAW)[0]
        grams.append(z @ z[:n].T)
    grams = np.stack(grams)
    result = {}
    for d in t.c.DOMAINS:
        omitted = np.asarray(labels) == d
        estimates = predict(
            grams, np.flatnonzero(~omitted), np.flatnonzero(omitted), target
        )
        ref = target[omitted]
        for key, pred in estimates.items():
            err = np.sum((ref - pred) ** 2) / np.sum(ref**2)
            result.setdefault(key, {"omitted": []})["omitted"].append(float(err))
    pred = predict(grams, np.arange(n), np.arange(n, total), target)
    basis = t.frame()[2:]
    offset = 0
    for name in (t.A, t.B, t.NULL):
        size = len(panels[name])
        raw = np.fromfile(t.marker(name).with_suffix(".bin"), dtype="<f4").reshape(
            2, size, t.s.D
        )
        goal = m.expand(t.joint(raw.mean(axis=0, dtype="d")) @ basis.T)
        for key, values in pred.items():
            result[key][name] = check.describe(goal, values[offset : offset + size])
        offset += size
    study.save(DONE, cfg, result, checked)
    for key, values in result.items():
        print(key, [round(z, 4) for z in score(values)], flush=True)
    print("Candidates", passing(result), flush=True)


def job():
    from campaign import Work

    return Work(
        "predict-multiple",
        DONE,
        ("./torch-run", "dense_predict_pool.py"),
        (check.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
