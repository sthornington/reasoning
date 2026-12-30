"""How much of the interaction does each exported update predict on its own?"""

import math
from pathlib import Path

import dense_component as comp
import dense_predict_fit as fit
from binding_portable import checksum
from width_study import read

m, t, f, net, study = fit.m, fit.t, fit.f, fit.net, fit.study
d = comp.d
DONE = fit.ROOT / "diagnostic.json"
OLD, NEW = KINDS = ("original", "selected")


def setup():
    return {
        "program": checksum(Path(__file__)),
        "old": read(f.DONE)["digest"],
        "new": read(fit.DONE)["digest"],
        "choice": m.checked()["winner"],
        "signals": read(d.READY)["digest"],
        "component": read(comp.READY)["digest"],
        "capture": read(d.SEEN)["digest"],
        "teacher": read(t.DONE)["digest"],
    }


def describe(given, prediction):
    import numpy as np

    parts = comp.summarize(given, prediction)
    u, v = map(np.linalg.norm, (given, prediction))
    if min(u, v) < 1e-10:
        raise ValueError("Empty prediction")
    cosine = np.sum(given * prediction) / (u * v)
    error = np.sum((given - prediction) ** 2) / (u * u)
    return [*parts, float(cosine), float(v / u), float(error)]


def checked(file=DONE):
    data = study.load(file, setup())
    if set(data) != set(KINDS):
        raise ValueError("Missing comparison")
    for values in data.values():
        if set(values) != set(t.SPLITS):
            raise ValueError("Incomplete diagnostic")
        for z in values.values():
            if (
                len(z) != 9
                or not all(map(math.isfinite, z))
                or not math.isclose(sum(z[:4]), 1.0, abs_tol=1e-6)
                or min(z[:4]) < 0
                or max(abs(z[4]), abs(z[6])) > 1.00001
                or min(z[5], z[7]) <= 0
                or z[8] < 0
                or not math.isclose(z[8], 1 + z[7] ** 2 - 2 * z[7] * z[6], abs_tol=1e-7)
            ):
                raise ValueError("Invalid diagnostic")
    return data


def run():
    if DONE.exists():
        return checked()
    import numpy as np

    import bit_tensors
    from dense_count_fit import load

    cfg = setup()
    d.captured()
    comp.ready()
    fit.checked()
    panels = t.panels()
    t.complete()
    h, coords, score, _ = m.training()
    frame = t.frame()[2:]
    for name, items in panels.items():
        if name == t.FIT:
            continue
        states = np.fromfile(t.marker(name).with_suffix(".bin"), dtype="<f4").reshape(
            2, len(items), t.s.D
        )
        coords = np.vstack([coords, t.joint(states.mean(axis=0, dtype="d")) @ frame.T])
    n = sum(map(len, panels.values()))
    x = np.memmap(d.TRACE, dtype="<f4", mode="r", shape=(n, net.stride(f.BASE)))
    data = {}
    for kind, layer, path in (
        (OLD, f.LAYER, f.path(f.TRANSFER)),
        (NEW, cfg["choice"][0], fit.path(f.TRANSFER)),
    ):
        branch = h[:, layer * net.DIM : (layer + 1) * net.DIM].astype("d")
        w = load(bit_tensors.library(), path)
        a, b = fit.keys(layer)
        patches = d.directions(
            coords,
            t.joint(branch),
            score,
            m.features(x, layer),
            w[a].astype("d"),
            w[b].astype("d"),
        )
        if kind == OLD and not np.array_equal(
            patches, np.memmap(d.PATCH, dtype="<f4", mode="r", shape=patches.shape)
        ):
            raise ValueError("Failed to reproduce original changes")
        j = 0
        series = {}
        for split, rows in panels.items():
            block = patches[j : j + len(rows)].astype("d")
            series[split] = describe(block[:, 0], block[:, -1])
            j += len(rows)
        data[kind] = series
    study.save(DONE, cfg, data, checked)
    for k, results in data.items():
        for split, z in results.items():
            print(k, split, [round(v, 4) for v in z], flush=True)


def job():
    from campaign import Work

    return Work(
        "predict-diagnostic",
        DONE,
        ("./torch-run", "dense_predict_check.py"),
        (fit.DONE, comp.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
