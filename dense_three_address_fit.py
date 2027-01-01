"""Fit a hard attention head to point at a requested value, with fixed-size controls."""

import struct
from pathlib import Path

import dense_three_address_gate as gate
from binding_portable import checksum
from width_study import read

trace, tr = gate.trace, gate.tr
p, j, word = trace.p, trace.j, trace.word
ROOT = trace.ROOT / "copy"
SCRIPT = Path(__file__)
READY = ROOT / "weights.json"
BASE, DIRECT, DELAY, CONTROL, RESET = ORDER = (
    "zero",
    "direct",
    "offset",
    "shifted",
    "restore",
)
# Layer index, relative value offset, shift of target in three matched records.
DESIGN = {DIRECT: (12, 0, 0), DELAY: (6, 17, 0), CONTROL: (6, 17, 1)}
HEADER = struct.Struct("<iiff")
GAIN = 24.0
PARAMETERS = trace.WIDTH + 3 * tr.d.FEATURES
BYTES = HEADER.size + 4 * PARAMETERS


def config():
    return {
        "driver": checksum(SCRIPT),
        "gate": checksum(Path(gate.__file__)),
        "states": read(trace.READY)["digest"],
        "command": read(tr.marker(gate.KEY))["digest"],
        "short": read(tr.d.marker(gate.KEY))["digest"],
        "model": word.deployment(word.PLUS)[1],
        "template": checksum(trace.SCRIPT),
    }


def features(path, seq, layer, start, end):
    import numpy as np

    maxlen = max(map(len, seq[start:end]))
    data = np.zeros((end - start, maxlen, trace.WIDTH), dtype=np.float32)
    sites = []
    for i, (offset, _) in enumerate(trace.spans(seq)[start:end]):
        q = seq[start + i]
        state = np.memmap(
            path,
            mode="r",
            offset=offset,
            dtype="<f2",
            shape=(len(trace.LAYERS), len(q), trace.WIDTH),
        )
        pos = [a[0] for a in p.card_positions(q)[:3]]
        if min(pos) < 17:
            raise ValueError("Truncated record")
        sites.append(pos)
        data[i, : len(q)] = gate.normalize(
            state[trace.LAYERS.index(layer)].astype(np.float32)
        )
    return data, np.array(sites), np.array(list(map(len, seq[start:end])))


def optimize(x, target, lengths, penalty=0.00001):
    import numpy as np
    from scipy.optimize import minimize

    n, t, width = x.shape
    if (
        target.shape != (n,)
        or lengths.shape != (n,)
        or not np.all((target >= 0) & (target < lengths) & (lengths <= t))
    ):
        raise ValueError("Invalid training pointers")
    padding = np.arange(t)[None, :] >= lengths[:, None]
    flat = x.reshape(n * t, width)
    examples = np.arange(n)

    def objective(w):
        scores = (flat @ w.astype(np.float32)).astype(float).reshape(n, t)
        scores[padding] = -np.inf
        scores -= scores.max(axis=1, keepdims=True)
        y = np.exp(scores)
        total = y.sum(axis=1)
        loss = np.mean(np.log(total) - scores[examples, target]) + penalty * (w @ w) / 2
        y /= total[:, None]
        y[examples, target] -= 1
        grad = (y.ravel().astype(np.float32) @ flat).astype(float) / n + penalty * w
        return loss, grad

    opt = minimize(
        objective,
        np.zeros(width),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 65, "gtol": 1.0e-6},
    )
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all() or opt.fun >= np.log(t):
        raise ValueError("Failed pointer fit")
    return opt.x.astype("<f4")


def evaluate(x, sites, lengths, key, delay):
    import numpy as np

    scores = (x.reshape(-1, x.shape[-1]) @ key).reshape(x.shape[:2])
    scores[np.arange(x.shape[1])[None, :] >= lengths[:, None]] = -np.inf
    i = np.arange(len(x))
    pick = scores.argmax(axis=1) + delay
    right = pick == sites[i, i % 3]
    target = scores[i[:, None], sites - delay].argmax(axis=1)
    return [
        int(right.sum()),
        int(right.reshape(-1, 3).all(axis=1).sum()),
        int((target == i % 3).sum()),
        int((pick == sites[:, 0]).sum()),
    ]


def path(arm):
    if arm not in ORDER:
        raise ValueError("Unknown head")
    return ROOT / ((BASE if arm == RESET else arm) + ".bin")


def checked(file=READY):
    doc = j.c.load(file, config())
    vector = trace.b.vector(word.deployment(word.PLUS)[3]).read_bytes()
    if set(doc["files"]) != set(ORDER[:-1]) or len(set(doc["files"].values())) != 4:
        raise ValueError("Wrong head comparisons")
    for arm, sha in doc["files"].items():
        data = path(arm).read_bytes()
        layer, delta, *_ = DESIGN.get(arm, DESIGN[DIRECT])
        if (
            len(data) != len(vector) + BYTES
            or data[: len(vector)] != vector
            or checksum(path(arm)) != sha
            or HEADER.unpack_from(data, len(vector))
            != (layer, delta, 0.5, 0.0 if arm == BASE else GAIN)
        ):
            raise ValueError("Changed copy head")
    if set(doc["scores"]) != set(DESIGN):
        raise ValueError("Missing comparisons")
    for metrics in doc["scores"].values():
        if len(metrics) != 2 or any(
            not 0 <= v <= m
            for values in metrics
            for v, m in zip(values, [72, 24, 72, 72], strict=True)
        ):
            raise ValueError("Impossible location score")
    if len(doc["when"]) != 2 or any(
        not 0 <= v <= m
        for values, limits in zip(
            doc["when"], ([144, 144, 2616], [72, 72, 684]), strict=True
        )
        for v, m in zip(values, limits, strict=True)
    ):
        raise ValueError("Impossible timing score")
    return doc


def fit():
    import numpy as np

    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    data = trace.checked()
    seq = trace.pairs.checked()
    dev, held = gate.frames()
    query = gate.fit(*dev).astype("<f4")
    when = [gate.measure(x @ query, y) for x, y in (dev, held)]
    del dev, held
    print("Timing", when, flush=True)
    vector = trace.b.vector(word.deployment(word.PLUS)[3]).read_bytes()
    files, results = {}, {}
    for arm, (layer, delay, rotate) in DESIGN.items():
        x, slots, lengths = features(data, seq, layer, 0, 72)
        ids = np.arange(72)
        target = slots[ids, (ids + rotate) % 3] - delay
        key = optimize(x, target, lengths)
        results[arm] = [evaluate(x, slots, lengths, key, delay)]
        del x
        results[arm].append(evaluate(*features(data, seq, layer, 72, 144), key, delay))
        print("Address", arm, results[arm], flush=True)
        for name in (BASE, arm) if arm == DIRECT else (arm,):
            payload = (
                vector
                + HEADER.pack(layer, delay, 0.5, 0.0 if name == BASE else GAIN)
                + key.tobytes()
                + query.T.tobytes()
            )
            path(name).write_bytes(payload)
            if path(name).read_bytes() != payload:
                raise ValueError("Incomplete branch")
            files[name] = checksum(path(name))
    j.c.save(READY, cfg, {"files": files, "scores": results, "when": when}, checked)


def job():
    from campaign import Work

    return Work(
        "address-head-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--address-head"),
        (trace.READY, tr.marker(gate.KEY), word.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit()
