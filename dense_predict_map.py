"""Find a compact projection that predicts a teacher contrast without related prompts."""

import math
from pathlib import Path

import dense_interior_fit as f
from binding_portable import checksum
from skills_probe import digest

p, net, t, study = f.p, f.net, f.t, f.study
ROOT = f.ROOT / "predict"
DONE = ROOT / "screen.json"
RAW, RMS = MODES = ("raw", "rms")
METHODS = tuple((i, k) for i in range(net.DEPTH) for k in MODES)
REFERENCE = (f.LAYER, RAW)


def inputs():
    return {
        "source": checksum(Path(__file__)),
        "calibration": f.config(),
        "tasks": digest([q.domain for q in t.panels()[t.FIT]]),
        "modes": list(MODES),
        "widths": list(net.WIDTHS),
    }


def features(raw, layer):
    begin = net.SPAN + sum(net.WIDTHS[:layer])
    return raw[:, begin : begin + net.WIDTHS[layer]].astype("d")


def training():
    import numpy as np

    f.captured()
    study.captured(study.GUARD)
    panels = t.panels()
    teacher = t.checked(t.config(panels), panels, t.FIT)
    raw = np.fromfile(t.marker(t.FIT).with_suffix(".bin"), dtype="<f4").reshape(
        2, p.N, t.s.D
    )
    c = t.joint(raw.mean(axis=0, dtype="d")) @ t.frame()[2:].T
    scores = np.mean([run[t.s.OPEN] for run in teacher["runs"]], axis=0)
    h = np.memmap(f.TRACE, dtype="<f4", mode="r", shape=(p.N, net.stride(f.BASE)))
    labels = [q.domain for q in panels[t.FIT]]
    return h, c, t.joint(scores[:, None])[:, 0], labels


def design(x, g, mode):
    import numpy as np

    if (
        x.ndim != 2
        or g.ndim != 2
        or not len(g)
        or len(g) >= g.shape[1]
        or x.shape[1] != g.shape[1]
        or mode not in MODES
        or not np.isfinite(x).all()
        or not np.isfinite(g).all()
    ):
        raise ValueError("Invalid protected features")
    scale = np.ones(x.shape[1])
    if mode == RMS:
        scale = np.sqrt(np.mean(g * g, axis=0))
        if not np.any(scale > 0):
            raise ValueError("Missing channel scale")
        scale = np.maximum(scale, 0.1 * np.median(scale[scale > 0]))
    q = np.linalg.qr((g / scale).T, mode="reduced")[0]
    z = x / scale
    z -= (z @ q) @ q.T
    if not np.isfinite(z).all() or np.linalg.norm(z) < 1e-9:
        raise ValueError("Degenerate projection")
    return z, scale


def ridge(z, y):
    import numpy as np

    if z.ndim != 2 or y.ndim != 2 or len(z) != len(y) or not len(z):
        raise ValueError("Mismatched ridge data")
    kernel = z @ z.T
    scale2 = float(np.trace(kernel) / len(z))
    if not 1e-18 < scale2 < math.inf:
        raise ValueError("Empty training rows")
    return z.T @ np.linalg.solve(kernel + scale2 * p.RIDGE * np.eye(len(z)), y)


def expand(c):
    import numpy as np

    return (c[:, None, :] * np.array([1, -1, -1, 1])[None, :, None]).reshape(
        -1, c.shape[1]
    )


def errors(z, c, labels):
    import numpy as np

    y = expand(c)
    groups = np.asarray(labels)
    if (
        len(z) != len(y)
        or len(labels) != len(z)
        or set(labels) != set(t.c.DOMAINS)
        or np.any(groups.reshape(-1, 4) != groups[::4, None])
    ):
        raise ValueError("Broken task split")
    result = []
    for name in t.c.DOMAINS:
        test = groups == name
        pred = z[test] @ ridge(z[~test], y[~test])
        denom = np.sum(y[test] ** 2)
        if not denom > 1e-16:
            raise ValueError("Missing teacher interaction")
        result.append(float(np.sum((pred - y[test]) ** 2) / denom))
    return result


def select(records):
    if len(records) != len(METHODS):
        raise ValueError("Incomplete layer map")
    for (layer, mode), rec in zip(METHODS, records, strict=True):
        if (
            rec[:2] != [layer, mode]
            or len(rec[2]) != len(t.c.DOMAINS)
            or not all(0 <= v < 1e12 for v in rec[2])
        ):
            raise ValueError("Invalid prediction score")
    return min(records, key=lambda r: sum(r[2]))[:2]


def checked(file=DONE):
    data = study.load(file, inputs())
    if data["winner"] != select(data["rows"]):
        raise ValueError("Different selected layer")
    return data


def run():
    if DONE.is_file():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = inputs()
    raw, c, _, labels = training()
    records = []
    for layer, mode in METHODS:
        g = p.t.fit.feature(study.GUARD, layer)
        z, _ = design(features(raw, layer), g, mode)
        losses = errors(z, c, labels)
        records.append([layer, mode, losses])
        print(layer, mode, round(sum(losses) / len(losses), 5), flush=True)
    data = {"winner": select(records), "rows": records}
    study.save(DONE, cfg, data, checked)
    print("Selected", *data["winner"], flush=True)


def job():
    from campaign import Work

    return Work(
        "predict-map",
        DONE,
        ("./torch-run", "dense_predict_map.py"),
        (f.DONE, f.marker(f.RESET)),
    )


if __name__ == "__main__":
    run()
