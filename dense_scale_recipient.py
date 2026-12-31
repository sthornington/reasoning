"""Refit the two existing layer 23 channels inside the actual narrow network."""

import math
from pathlib import Path

import dense_scale_reader_trace as v
from binding_portable import checksum
from width_study import read

l, t, x, c, j = v.a, v.t, v.x, v.c, v.j
p, a, h, f = l.p, t.d.a, t.h, t.f
ROOT = v.ROOT / "write"
SCRIPT = Path(__file__)
READY = ROOT / "edits.json"
GAINS = {"silent": 0, "own": 1, "inverse": -1, "triple": 3, "open": 1}
ARMS = tuple(GAINS)
K = 2 * a.LAYER
LO, HI = a.A, a.B


def config():
    return {
        "code": checksum(SCRIPT),
        "reader": read(l.READY)["digest"],
        "capture": [read(v.stage().marker(m))["digest"] for m in v.ORDER],
        "source": read(t.d.READY)["digest"],
        "pair": read(a.READY)["digest"],
        "adjust": checksum(h.SCRIPT),
    }


def files(m):
    if m not in ARMS:
        raise ValueError("Unknown arm")
    return t.d.files(x.FIT)[0], ROOT / (m + ".gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    ref = t.d.checked()["refs"][x.FIT]
    if (
        set(doc["refs"]) != set(ARMS)
        or set(doc["metrics"]) != set(ARMS)
        or len({z["adapter"] for z in doc["refs"].values()}) != len(ARMS)
        or doc["pair"] != a.checked()["pair"]
    ):
        raise ValueError("Missing independent exports")
    for m, info in doc["refs"].items():
        if any(info[k] != ref[k] for k in ("parameters", "model", "bytes")) or info[
            "bytes"
        ] != sum(q.stat().st_size for q in files(m)):
            raise ValueError("Changed budget")
        if verify:
            t.r.t.a.verify(info, files(m))
        vals = doc["metrics"][m]
        if (
            len(vals) != 4
            or any(not math.isfinite(z) or z < 0 for z in vals)
            or vals[0] > 0.02
            or (m != "open" and vals[1] > 0.01)
            or vals[2] > t.r.N
            or vals[3] > len(x.HISTORY)
        ):
            raise ValueError("Invalid serialized product")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return t.d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def write_pair(old, pair, base, projection, scale, value, gain):
    import numpy as np

    gate, up, down = base
    g, u = (projection / scale[:, None]).T
    if (
        any(np.any(old[name + HI]) for name in (a.GATE, a.UP))
        or np.any(old[a.DOWN + LO][4:])
        or np.any(old[a.DOWN + HI][:, 4:])
    ):
        raise ValueError("Source channels already edited")
    new = dict(old)
    for name, delta in (
        (a.GATE, np.stack((g, -g)) - gate),
        (a.UP, np.stack((u, u)) - up),
    ):
        new[name + LO] = delta.astype("<f2")
        new[name + HI] = np.zeros_like(old[name + HI])
        new[name + HI][pair] = np.eye(2)
    new[a.DOWN + LO] = old[a.DOWN + LO].copy()
    new[a.DOWN + HI] = old[a.DOWN + HI].copy()
    new[a.DOWN + LO][4:6, pair] = np.eye(2)
    new[a.DOWN + HI][:, 4:6] = 4 * (gain * np.stack((value, -value), axis=1) - down)
    if any(
        new[k].shape != q.shape or not np.isfinite(new[k]).all() for k, q in old.items()
    ):
        raise ValueError("Changed parameter count or nonfinite edit")
    return new


def audit(new, pair, base, scale, train, guards, expected, value, gain):
    import numpy as np

    def read_factor(name, old):
        return old + new[name + HI][pair].astype(float) @ new[name + LO].astype(float)

    g, u = [
        read_factor(name, old)
        for name, old in zip((a.GATE, a.UP), base[:2], strict=True)
    ]
    d = (
        base[2]
        + new[a.DOWN + HI][:, 4:6].astype(float)
        @ new[a.DOWN + LO][4:6, pair].astype(float)
        / 4
    )

    def actual(z):
        h = (z * scale) @ g.T
        return h / (1 + np.exp(-np.clip(h, -100, 100))) * ((z * scale) @ u.T) @ d.T

    ref = expected[:, None] * value
    train_out = actual(train)
    guard_out = actual(guards)
    norm = np.linalg.norm(ref)
    return [
        float(np.linalg.norm(train_out - gain * ref) / norm),
        float(np.linalg.norm(guard_out) / norm),
        int(np.sum((train_out @ value) * expected > 0)),
        int(
            np.sum(
                np.linalg.norm(guard_out, axis=1)
                > np.median(np.linalg.norm(ref, axis=1)) * 0.1
            )
        ),
    ]


def data():
    import numpy as np

    for m in v.ORDER:
        v.validate(m)
    train = t.trace(v.stage(), c.BASE)
    states = l.normalize(train[:, K * f.W : (K + 1) * f.W])
    inputs, guards = states[: t.r.N], states[t.r.N :]
    y = p.labels(l.s.study()[l.s.TRAIN], p.f.teacher.checked(l.s.TRAIN)["rows"])
    w = l.readout(inputs, y)[:, 1:3]
    rms = float(
        np.median(
            np.sqrt(np.mean(train[:, 51 * f.W : 52 * f.W].astype(float) ** 2, axis=1))
        )
    )
    return inputs, guards, w, rms


def material(gg, paths, pair):
    import numpy as np

    ab = gg.GGUFReader(str(paths[1]))
    if (
        ab.fields["adapter.lora.alpha"].contents() != a.ALPHA
        or a.ALPHA != 2
        or a.WIDTH != f.W
    ):
        raise ValueError("Unexpected rank convention")
    old = {q.name: q.data for q in ab.tensors}
    table = {q.name: q for q in gg.GGUFReader(str(paths[0])).tensors}

    def unpack(name, n, which):
        q = table[name]
        if q.tensor_type != gg.GGMLQuantizationType.Q3_K:
            raise ValueError("Unexpected layer quantization")
        return gg.dequantize(q.data.reshape(n, -1)[which], q.tensor_type).astype(float)

    scale = np.sqrt(f.W) * table[a.NORM].data.ravel().astype(float)
    gate, up = [unpack(name, a.HIDDEN, pair) for name in (a.GATE, a.UP)]
    down = unpack(a.DOWN, f.W, slice(None))[:, pair]
    down += old[a.DOWN + HI].astype(float) @ old[a.DOWN + LO][:, pair].astype(float) / 4
    emb = p.f.g.tab.matrix(gg, paths[0], f.W)
    heads = gg.dequantize(
        emb.data.reshape(p.f.g.tab.VOCAB, -1)[list(p.f.TOKENS)], emb.tensor_type
    ).astype(float)
    return old, (gate, up, down), scale, heads, table["output_norm.weight"].data.ravel()


def run():
    import numpy as np

    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    inputs, guards, w, rms = data()
    protected = h.adjust(inputs, guards, w)
    expected = np.prod(inputs @ w, axis=1)
    pair = a.checked()["pair"]
    gg = bit_tensors.library()
    _, ref, paths = t.d.deployment(x.FIT)
    t.r.t.a.verify(ref, paths)
    old, base, scale, heads, norm = material(gg, paths, pair)
    value = a.design(heads, norm, rms, float(np.median(np.abs(expected))))
    refs = {}
    metrics = {}
    for m, gain in GAINS.items():
        mats = write_pair(
            old, pair, base, w if m == "open" else protected, scale, value, gain
        )
        out = files(m)[1]
        a.write(gg, out, mats)
        saved = {q.name: q.data for q in gg.GGUFReader(str(out)).tensors}
        metrics[m] = audit(
            saved, pair, base, scale, inputs, guards, expected, value, gain
        )
        refs[m] = {**ref, "adapter": checksum(out)}
        print("Measured recipient edit", m, metrics[m], flush=True)
    t.r.t.a.verify(ref, paths)
    j.c.save(
        READY,
        cfg,
        {"refs": refs, "metrics": metrics, "pair": pair},
        lambda file: checked(file, True),
    )


def job():
    from campaign import Work

    return Work(
        "scale-recipient-exports",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-recipient"),
        tuple(v.stage().marker(m) for m in v.ORDER),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
