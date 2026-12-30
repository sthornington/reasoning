"""Distill a frozen wider readout into the last existing down projection."""

import math
import sys

import rule_vote_port as port
import rule_vote_span as span
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = span.ROOT.parent / "project"
DONE = ROOT / "fit.json"
FORECAST = ROOT / "forecast.json"
KEY = "blk.25.ffn_down.weight.lora_"
MODES = ("contrast", "soft", "hard", "shuffle", "drop", "extra")
RIDGE = 0.0001
SEED = 317027
DIM = 3072
EPS = 1.0e-5


class Study:
    def __init__(self, width, parent, label):
        self.ROOT = ROOT / width
        self.DONE = DONE
        self.width = width
        self.PARENT = parent
        self.ARMS = tuple("project" + label + "-" + mode for mode in MODES)
        self.reset = "project" + label + "-origin"
        self.CONTROLS = {
            k: (parent, *(b for b in self.ARMS if b != k)) for k in self.ARMS
        }

    def path(self, k):
        if k not in self.ARMS:
            raise ValueError("Unexpected adapter")
        return self.ROOT / (k + ".gguf")

    def model(self, k):
        self.path(k)
        return files(self.width)[0]

    def records(self):
        return records()


WIDE = Study("low", span.PARENT, "162")
SMALL = Study("compact", port.PARENT, "138")
STUDIES = (SMALL, WIDE)


def files(width):
    import rule_vote_decode as d

    return d.files(width)


def parent(s):
    return read((port.small if s == SMALL else span.v.p).DONE)["data"]["files"][
        s.PARENT
    ]


def config():
    import rule_vote_decode as d

    return {
        "version": 1,
        "sites": read(d.TRAIN)["digest"],
        "source": d.train_cfg(),
        "seed": SEED,
        "ridge": RIDGE,
        "modes": list(MODES),
        "parent": {
            s.width: [parent(s)[x] for x in ("model", "sha256")] for s in STUDIES
        },
    }


def signals():
    import numpy as np

    import rule_vote_decode as d

    d.tr.checked()
    d.compact.checked()
    if d.checked_train()["low"]["site"] != 29:
        raise ValueError("Changed selection")
    y = d.labels()
    prediction = d.leave_one(d.training("low")[:, 29].astype("d"), y)
    return np.clip(2 * prediction, -2, 2), 2 * y


def targets(soft, hard, margin):
    import numpy as np

    if any(v.shape != (216,) or not np.isfinite(v).all() for v in (soft, hard, margin)):
        raise ValueError("Expected twelve calibration pairs")
    residual = soft - margin
    grouped = residual.reshape(24, 9)
    contrast = (grouped - grouped.mean(axis=1, keepdims=True) + grouped.mean()).ravel()
    rng = np.random.default_rng(SEED)
    shuffle = np.concatenate([rng.permutation(r) for r in soft.reshape(24, 9)])
    return {
        "contrast": contrast,
        "extra": contrast,
        "soft": residual,
        "hard": hard - margin,
        "shuffle": shuffle - margin,
    }


def rms(x):
    import numpy as np

    return np.sqrt(np.mean(x.astype("d") ** 2, axis=1) + EPS)


def weights(s):
    import bit_tensors

    path, adapter = files(s.width)
    base = parent(s)
    if checksum(path) != base["model"] or checksum(adapter) != base["sha256"]:
        raise ValueError("Changed student")
    gg = bit_tensors.library()
    original = gg.GGUFReader(str(adapter))
    if float(original.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8.0:
        raise ValueError("Wrong adapter scale")
    matrices = {t.name: t.data.copy() for t in original.tensors}
    model = gg.GGUFReader(str(path))
    tables = {t.name: t for t in model.tensors}
    if (
        "output.weight" in tables
        or abs(
            model.fields["mistral3.attention.layer_norm_rms_epsilon"].contents() - EPS
        )
        > 1e-10
    ):
        raise ValueError("Changed normalization or head")
    for t in model.tensors:
        if (
            t.name.startswith("blk.25.ffn_")
            and t.name.endswith(".weight")
            and t.name + ".lora_a" in matrices
            and "down" not in t.name
        ):
            raise ValueError("Unaccounted prior factor")
    return gg, matrices, tables


def head(gg, tables):
    t = tables["token_embd.weight"]
    ids = [span.v.YES, span.v.NO, 19267, 1488]
    h = gg.dequantize(t.data.reshape(131072, -1)[ids], t.tensor_type).astype("d")
    return h * tables["output_norm.weight"].data.ravel()


def write_direction(h):
    import numpy as np

    target = np.array([0.5, -0.5, 0.0, 0.0])
    u = h.T @ np.linalg.solve(h @ h.T, target)
    if not np.allclose(h @ u, target, atol=1e-8):
        raise ValueError("Unstable output rows")
    return u


def project(gg, t, x):
    import numpy as np

    data = t.data.reshape(t.data.shape[-2], -1)
    result = np.empty((len(x), len(data)), dtype="f")
    for i in range(0, len(data), 384):
        w = gg.dequantize(data[i : i + 384], t.tensor_type).astype("f", copy=False)
        result[:, i : i + len(w)] = x @ w.T
    return result


def features(s, gg, tables, mats, transfer):
    import numpy as np

    import rule_vote_decode as d

    path = (
        d.trace(s.width)
        if transfer
        else (d.compact.RESIDUAL if s == SMALL else d.tr.TRACE)
    )
    n = 864 if transfer else 216
    buf = np.memmap(path, mode="r", dtype="<f4", shape=(n, d.tr.STRIDE // 4))
    x = buf[:, 50 * DIM : 51 * DIM].copy()
    y = buf[:, 51 * DIM : 52 * DIM].copy()
    margin = buf[:, -4].astype("d") - buf[:, -3]
    w = tables["blk.25.ffn_norm.weight"].data.ravel()
    pre = ((x / rms(x)[:, None]) * w).astype("f")
    gate = project(gg, tables["blk.25.ffn_gate.weight"], pre)
    up = project(gg, tables["blk.25.ffn_up.weight"], pre)
    z = gate / (1 + np.exp(-gate)) * up
    a, b = (mats[KEY + k].astype("d") for k in ("a", "b"))
    if a.shape != (4, z.shape[1]) or b.shape != (DIM, 4):
        raise ValueError("Wrong original rank")
    update = project(gg, tables["blk.25.ffn_down.weight"], z) + 2 * (z @ a.T) @ b.T
    err = np.linalg.norm(update - (y - x)) / np.linalg.norm(y - x)
    h = head(gg, tables)
    reconstructed = y @ (h[0] - h[1]) / rms(y)
    delta = np.abs(margin - reconstructed)
    check = {
        "relative": float(err),
        "mae": float(delta.mean()),
        "worst": float(delta.max()),
        "disagree": int(((margin > 0) != (reconstructed > 0)).sum()),
    }
    print(s.width, "check" if transfer else "calibration", check, flush=True)
    if not 0 <= err < 0.15 or not np.isfinite(delta).all():
        raise ValueError("Check dequantization and projection")
    return z.astype("d"), y, margin, h, a, b, check


def truncate(z, a, b):
    import numpy as np

    q, r = np.linalg.qr(b, mode="reduced")
    _, _, v = np.linalg.svd((z @ a.T) @ r.T, full_matrices=False)
    basis = v[:3].T
    return basis.T @ r @ a, q @ basis


def fit(z, y, m, h, a, b, soft, hard):
    import numpy as np

    # A unit scalar adds one unnormalized point to YES minus NO only.
    u = write_direction(h)
    ca, cb = truncate(z, a, b)
    forgotten = 2 * (
        (z @ a.T) @ (b.T @ (h[0] - h[1])) - (z @ ca.T) @ (cb.T @ (h[0] - h[1]))
    )
    kernel = z @ z.T
    kernel.flat[:: len(z) + 1] += RIDGE * kernel.trace() / len(z)
    values = targets(soft, hard, m)
    modes = list(values)
    rhs = np.stack(
        [rms(y) * values[k] + (0 if k == "extra" else forgotten) for k in modes], axis=1
    )
    solve = z.T @ np.linalg.solve(kernel, rhs)
    if not np.isfinite(solve).all():
        raise ValueError("Nonfinite regression")
    for name in MODES:
        if name == "drop":
            fa, fb = np.pad(ca, ((0, 1), (0, 0))), np.pad(cb, ((0, 0), (0, 1)))
        else:
            key = solve[:, modes.index(name)]
            scale = math.sqrt(np.linalg.norm(u) / np.linalg.norm(key))
            if name == "extra":
                fa = np.pad(np.vstack([a, key * scale]), ((0, 3), (0, 0)))
                fb = np.pad(np.column_stack([2 * b, u / scale]), ((0, 0), (0, 3)))
            else:
                fa = np.vstack([ca, key * scale])
                fb = np.column_stack([cb, u / (2 * scale)])
        yield np.ascontiguousarray(fa, dtype="f2"), np.ascontiguousarray(fb, dtype="f2")


def score(z, y, m, h, a, b, na, nb):
    import numpy as np

    new = (8 / len(na)) * (z @ na.astype("d").T) @ nb.astype("d").T
    delta = new - 2 * (z @ a.T) @ b.T
    value = (m * rms(y) + delta @ (h[0] - h[1])) / rms(y + delta)
    if not np.isfinite(value).all():
        raise ValueError("Bad forecast")
    return value


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    arms = data["files"]
    if (
        doc["config"] != config()
        or digest(data) != doc["digest"]
        or set(arms) != {k for s in STUDIES for k in s.ARMS}
    ):
        raise ValueError("Unknown transfer")
    for s in STUDIES:
        base = parent(s)
        if (
            len({arms[k]["sha256"] for k in s.ARMS} | {base["sha256"]})
            != len(s.ARMS) + 1
        ):
            raise ValueError("Identical files")
        for k in s.ARMS:
            src = arms[k]
            params = 4 * (base["widths"][25] + DIM) if k == s.ARMS[-1] else 0
            if (
                src["model"] != base["model"]
                or src["widths"] != base["widths"]
                or src["sha256"] != checksum(s.path(k))
                or src["parameters"] != base["parameters"] + params
                or src["adapter"] != s.path(k).stat().st_size
                or src["bytes"] != src["adapter"] + s.model(k).stat().st_size
                or src["bytes"] != base["bytes"] + 2 * params
            ):
                raise ValueError("Changed physical export")
    return data


def run():
    import numpy as np

    soft, hard = signals()
    cfg = config()
    data = {"files": {}, "calibration": {}}
    for s in STUDIES:
        s.ROOT.mkdir(exist_ok=True, parents=True)
        gg, mats, tables = weights(s)
        *features_for_fit, check = features(s, gg, tables, mats, False)
        data["calibration"][s.width] = check
        base = parent(s)
        for k, (a, b) in zip(s.ARMS, fit(*features_for_fit, soft, hard), strict=True):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Invalid factor")
            saved = {**mats, KEY + "a": a, KEY + "b": b}
            span.rank.save_adapter(gg, s.path(k), saved, 32)
            size = s.path(k).stat().st_size
            predicted = score(*features_for_fit, a, b)
            data["files"][k] = {
                "model": base["model"],
                "widths": base["widths"],
                "parameters": base["parameters"] + (len(a) - 4) * (a.shape[1] + DIM),
                "bytes": base["bytes"] + size - base["adapter"],
                "adapter": size,
                "sha256": checksum(s.path(k)),
                "calibration": int(((predicted > 0) == (hard > 0)).sum()),
            }
            print(k, data["files"][k]["calibration"], size, flush=True)
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


def forecast_config():
    import rule_vote_decode as d

    return {
        "training": read(DONE)["digest"],
        "tests": [read(d.marker(s.width))["hashes"] for s in STUDIES],
    }


def forecasts(file=None):
    import rule_vote_decode as d

    doc = read(file or FORECAST)
    data = doc["data"]
    if (
        doc["config"] != forecast_config()
        or digest(data) != doc["digest"]
        or set(data["scores"]) != {k for s in STUDIES for k in (*s.ARMS, s.PARENT)}
    ):
        raise ValueError("Changed forecast")
    ordinary = d.checked()
    for s in STUDIES:
        for k in (*s.ARMS, s.PARENT):
            seq = data["scores"][k]
            if len(seq) != 864 or not all(map(math.isfinite, seq)):
                raise ValueError("Wrong scores")
            if (
                k == s.PARENT
                and [d.v.YES if x > 0 else d.v.NO for x in seq]
                != ordinary[s.width]["answer"]
            ):
                raise ValueError("Different original readout")
    return data


def forecast():
    import numpy as np

    import rule_vote_decode as d

    records()
    cfg = forecast_config()
    data = {"scores": {}, "checks": {}}
    labels = np.array([y == d.v.YES for x, y in d.pos.inputs()])
    for s in STUDIES:
        d.checked_capture(s.width)
        gg, mats, tables = weights(s)
        *args, check = features(s, gg, tables, mats, True)
        data["checks"][s.width] = check
        data["scores"][s.PARENT] = args[2].tolist()
        for k in s.ARMS:
            weights_new = {
                t.name: t.data for t in gg.GGUFReader(str(s.path(k))).tensors
            }
            result = score(*args, weights_new[KEY + "a"], weights_new[KEY + "b"])
            data["scores"][k] = result.tolist()
            print("Predicted", k, int(((result > 0) == labels).sum()), flush=True)
    tmp = FORECAST.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    forecasts(tmp)
    tmp.replace(FORECAST)


def jobs():
    import rule_vote_decode as d
    import rule_vote_normal as normal
    from campaign import Work

    yield Work(
        "vote-project-fit",
        DONE,
        ("./torch-run", "rule_vote_project.py", "fit"),
        (d.TRAIN, normal.DONE),
    )
    yield Work(
        "vote-project-forecast",
        FORECAST,
        ("./torch-run", "rule_vote_project.py", "forecast"),
        (DONE, d.DONE),
    )


if __name__ == "__main__":
    {"fit": run, "forecast": forecast}[sys.argv[1]]()
