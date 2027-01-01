"""Translate the position tests into four ordinary gate rows in the 2.28B model."""

import math
from pathlib import Path

import dense_three_stop as s
from binding_portable import checksum
from width_study import read

w, j = s.w, s.j
m, tr = w.m, w.tr
SCRIPT = Path(__file__)
ROOT = s.ROOT / "gate"
READY = ROOT / "fit.json"
EARLY, ANSWER, BOTH, BACK, RAW, FLIP = (
    "earlier",
    "answer",
    "both",
    "back",
    "reader",
    "flip",
)
ARMS = EARLY, ANSWER, BOTH, BACK, RAW, FLIP
ORIGINAL, RESET = w.PAD, w.RESET
ORDER = (ORIGINAL, *ARMS, RESET)
SHIFT = -16.0


def config():
    return {
        "driver": checksum(SCRIPT),
        "base": w.config(),
        "stop": checksum(s.SCRIPT),
        "fit": read(w.READY)["digest"],
        "train": read(s.TRACE)["digest"],
    }


def offsets(x, groups):
    """Ridge fit on the subspace perpendicular to all decision states."""
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve
    from scipy.linalg.blas import dsyrk

    if x.ndim != 2 or not 0 < len(x) < x.shape[1] or len(groups) != 3:
        raise ValueError("Bad gate constraints")
    d = x.shape[1]
    gram = np.zeros((d, d), dtype=float, order="F")
    rhs = np.empty((d, len(groups)))
    for k, rows in enumerate(groups):
        if (
            rows.ndim != 2
            or rows.shape[1] != d
            or not len(rows)
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Bad training region")
        rhs[:, k] = SHIFT * rows.mean(axis=0)
        for i in range(0, len(rows), 1024):
            gram = dsyrk(
                1.0 / len(rows),
                rows[i : i + 1024].T,
                beta=1.0,
                c=gram,
                lower=1,
                overwrite_c=1,
            )
    lam = np.trace(gram) / d
    if not 0 < lam < np.inf:
        raise ValueError("Invalid regularization")
    gram.flat[:: d + 1] += lam
    q, r = np.linalg.qr(x.T, mode="reduced")
    if np.min(np.abs(r.diagonal())) <= 1e-10:
        raise ValueError("Dependent decision states")
    chol = cho_factor(gram, lower=True, overwrite_a=True)
    beta = cho_solve(chol, rhs)
    p = cho_solve(chol, q)
    out = beta - p @ np.linalg.solve(q.T @ p, q.T @ beta)
    if not np.isfinite(out).all() or np.max(np.abs(x @ out)) > 1e-8:
        raise ValueError("Changed decision")
    return out


def training(x):
    import numpy as np

    s.check(s.TRAIN)
    earlier, answers, last = [], [], []
    seq = s.cases(s.TRAIN)
    with s.TRACE.with_suffix(".bin").open("rb") as f:
        for i, v in enumerate(seq):
            z = np.fromfile(f, dtype="<f4", count=v[2] * w.W).reshape(-1, w.W)
            if not np.isfinite(z).all():
                raise ValueError("Invalid training activation")
            if i % 2 == 0:
                earlier.append(z[:-2])
                last.append(z[-2])
                previous = z[:-1]
            elif not np.array_equal(z[:-1], previous):
                raise ValueError("Answer changed earlier positions")
            answers.append(z[-1])
    normalize = m.reader.normalize
    drift = float(np.max(np.linalg.norm(normalize(np.stack(last)) - x, axis=1)))
    if drift > 0.02:
        raise ValueError(f"Decision tap mismatch {drift}")
    return normalize(np.vstack(earlier)), normalize(np.stack(answers)), drift


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown gate")
    return ROOT / (name + ".lora.gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    parent = w.checked()["refs"][w.PAD]
    if (
        set(doc["refs"]) != set(ARMS)
        or set(doc["training"]) != {w.THREE, *ARMS}
        or not 0 <= doc["drift"] <= 0.02
    ):
        raise ValueError("Incomplete gates")
    if len({r["adapter"] for r in doc["refs"].values()}) != len(ARMS):
        raise ValueError("Repeated file")
    for k, ref in doc["refs"].items():
        if (
            ref != {**parent, "adapter": ref["adapter"]}
            or path(k).stat().st_size != w.files(w.PAD)[1].stat().st_size
            or (verify and checksum(path(k)) != ref["adapter"])
        ):
            raise ValueError("Gate deployment mismatch")
    for values in doc["training"].values():
        if (
            len(values) != 5
            or any(not math.isfinite(v) or v < 0 for v in values)
            or not 0 <= values[1] <= 288
        ):
            raise ValueError("Invalid gate measurement")
    return doc


def deployment(name):
    if name in (ORIGINAL, RESET):
        return w.deployment(w.PAD)
    return w.base()[0], checked()["refs"][name], (w.base()[2][0], path(name))


def fit():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    ref = w.checked(verify=True)
    _, base, paths = w.base()
    verify = tr.r.t.a.verify
    verify(base, paths)
    state = m.capture.states(m.MODEL)[0]
    x = m.reader.normalize(state[:288, 26])
    guards = m.reader.normalize(state[-384:, 26])
    earlier, answers, drift = training(x)
    print("Captured training regions", len(earlier), len(answers), drift, flush=True)
    regions = (earlier, answers, guards)
    delta = offsets(x, regions)
    a, b, c = delta.T
    move = {
        EARLY: a,
        ANSWER: b,
        BOTH: a + b,
        BACK: a + b,
        RAW: a + b + c,
        FLIP: a + b + c,
    }
    gg = bit_tensors.library()

    def tensors(file):
        return {v.name: v.data.copy() for v in gg.GGUFReader(str(file)).tensors}

    old = tensors(paths[1])
    layout = w.padded(old)
    states = np.vstack((x, guards))
    idx, data, scale, heads, gain = w.material(gg, paths[0], old, states)
    if idx.tolist() != ref["picked"]:
        raise ValueError("Different channels")
    y = m.targets(
        tr.questions("train"), m.product.f.teacher.checked(tr.s.TRAIN)["rows"]
    )
    raw = m.reader.readout(state[:288, 26], y)
    quiet = w.quiet.adjust(x, guards, raw)
    rms = float(np.median(np.sqrt(np.mean(state[:288, 51].astype(float) ** 2, axis=1))))
    doc = {"refs": {}, "training": {}, "drift": drift}
    for key in (w.THREE, *ARMS):
        weights = raw if key in (RAW, FLIP) else quiet
        gates, up, signs = w.factors(w.THREE, weights)
        signal = w.activate(x, gates, np.tile(up, (4, 1))) @ signs
        value = w.pair.design(heads, gain, rms, float(np.median(np.abs(signal))))
        if key in (BACK, FLIP):
            signal = -signal
        name = w.REVERSE if key in (BACK, FLIP) else w.THREE
        new = w.install(name, layout, idx, data, scale, weights, value)
        if key == w.THREE:
            saved = tensors(w.files(key)[1])
            if saved.keys() != new.keys() or any(
                not np.array_equal(new[n], saved[n]) for n in new
            ):
                raise ValueError("Failed to reproduce the original write")
        else:
            new[w.G + w.A][:] = 2 * ((gates + move[key]) / scale - data[0])
            if not np.isfinite(new[w.G + w.A]).all():
                raise ValueError("Nonfinite gate")
            target = path(key)
            w.pair.write(gg, target, new)
            saved = tensors(target)
            doc["refs"][key] = {**ref["refs"][w.PAD], "adapter": checksum(target)}
        metrics = [
            w.metric(saved, idx, data, scale, np.vstack((x, rows)), signal, value)
            for rows in regions
        ]
        result = [*metrics[0][:2], *(v[2] for v in metrics)]
        doc["training"][key] = result
        print("Serialized gate", key, result, flush=True)
    verify(base, paths)
    j.c.save(READY, cfg, doc, lambda file: checked(file, True))


def job():
    from campaign import Work

    return Work(
        "three-gate-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--three-gate"),
        (s.TRACE, w.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
