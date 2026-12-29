"""Match individual gate responses directly on the packed grid with protected contexts."""

import math

import rule_shield_capture as trace
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, r = trace.f, trace.r
ROOT = trace.ROOT
DONE = ROOT / "fit.json"
LIMIT = 128
METHODS = ("protected", "unprotected", "opposite")
SIZES = (256, 256, 2304, 72, 538, 64)


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown protection condition")
    return ROOT / (k + ".gguf")


def job():
    from campaign import Work

    return Work(
        "rule-shield-fit",
        DONE,
        ("./torch-run", "rule_shield.py"),
        (f.DONE, *(trace.marker(k) for k in trace.TRAIN)),
    )


def config():
    with r.trial.mix.source_snapshot():
        prior = f.checked()
        spec = read(f.DONE)["config"]
        files = {panel: trace.checked(panel)["states"] for panel in trace.TRAIN}
        if set(spec["train"]) != set(files) or set(files) != {
            "Development",
            "Replication",
        }:
            raise ValueError("Unapproved fit set")
    return {
        "version": 1,
        "source": files,
        "old": prior["files"]["matched"],
        "limit": LIMIT,
        "methods": list(METHODS),
        "groups": list(SIZES),
        "lessons": digest(trace.lesson.checked()),
        **{k: spec[k] for k in ("rows", "parent", "train", "parameters", "bytes")},
    }


def positions(cfg):
    import numpy as np

    seqs = trace.lesson.checked()
    controls = sum(n for _, n in seqs)
    work = []
    for panel in trace.TRAIN:
        src = trace.states(panel)
        values = np.fromfile(src, dtype=np.float32).reshape(-1, 3072).astype(np.float64)
        if checksum(src) != cfg["source"][panel] or not np.isfinite(values).all():
            raise ValueError("Invalid protected states")
        if panel == trace.TRAIN[0]:
            extra = values[:64]
            tools = values[64:controls]
            mask = np.zeros(len(tools), dtype=bool)
            mask[np.cumsum([0] + [n for _, n in seqs[64:-1]])] = True
            values = values[controls:]
        if len(values) != 144 * len(trace.TIMES):
            raise ValueError("Bad work positions")
        work.append(values)
    x0, g0, x1, g1 = f.observations(cfg)
    groups = (x1, x0, np.vstack(work), tools[mask], tools[~mask], extra)
    if (
        tuple(map(len, groups)) != SIZES
        or g0.shape != g1.shape
        or g0.shape != (SIZES[0], 24)
    ):
        raise ValueError("Unmatched protected groups")
    return groups, g0 - g1


def solve(q, unit, gram, cross, limit):
    """Exact quadratic loss decrease for each available one-step move, by row."""
    import numpy as np

    if (
        q.shape != unit.shape
        or unit.shape != cross.shape
        or q.ndim != 2
        or gram.shape != (q.shape[1], q.shape[1])
        or not 0 < limit <= q.shape[1]
        or not all(np.isfinite(v).all() for v in (unit, gram, cross))
    ):
        raise ValueError("Inconsistent discrete fit")
    available = (q > 0) & (q < 15) & (unit > 0)
    grad = cross.copy()
    cost = gram.diagonal() * unit**2
    update = np.zeros(q.shape, dtype=np.int16)
    predicted = np.zeros(len(q))
    for _ in range(limit):
        improvement = np.where(available, 2 * abs(grad) * unit - cost, -np.inf)
        idx = improvement.argmax(axis=1)
        best = improvement[np.arange(len(q)), idx]
        rows = np.flatnonzero(best > 0)
        if not len(rows):
            break
        at = rows, idx[rows]
        predicted[rows] += best[rows]
        update[at] = np.sign(grad[at])
        available[at] = False
        grad[rows] -= (update[at] * unit[at])[:, None] * gram[idx[rows]]
    delta = update * unit
    measured = ((2 * cross - delta @ gram) * delta).sum(axis=1)
    if (
        not np.allclose(measured, predicted, rtol=1e-8, atol=1e-12)
        or (measured < 0).any()
    ):
        raise ValueError("Loss decrease disagrees")
    return update


def propose(q, unit, groups, target):
    import numpy as np

    cross = target.T @ groups[0] / len(target)
    gram = np.zeros((q.shape[1], q.shape[1]), dtype=np.float64)
    for i, x in enumerate(groups):
        gram += x.T @ x / len(x)
        if i == 1:
            plain = solve(q, unit, gram, cross, LIMIT)
    protected = solve(q, unit, gram, cross, LIMIT)
    return {"protected": protected, "unprotected": plain, "opposite": -protected}


def metrics(groups, target, diff):
    import numpy as np

    errors = []
    for i, x in enumerate(groups):
        response = x @ diff.T
        if i == 0:
            response -= target
        errors.append(float(np.sqrt(np.mean(response**2))))
    return errors


def measure(gg, cfg):
    import numpy as np

    groups, target = positions(cfg)

    def score(diff):
        return metrics(groups, target, diff)

    data = f.write_updates(
        gg, cfg, lambda q, unit: propose(q, unit, groups, target), path, score
    )

    def gate(file):
        reader = gg.GGUFReader(str(file))
        tensor = r.b.p.values(reader)[0]
        rows = tensor.data.reshape(r.b.WIDTH, 12 * 144)[cfg["rows"]]
        return gg.dequantize(rows, tensor.tensor_type).astype(np.float64)

    previous = f.path("matched")
    data["scores"]["matched"] = score(gate(previous) - gate(f.PARENT))
    if checksum(previous) != cfg["old"]:
        raise ValueError("Changed previous edit")
    return data


def validate(cfg, data):
    files = data["files"]
    if (
        set(files) != set(METHODS)
        or len({cfg["old"], cfg["parent"], *files.values()}) != 5
        or any(
            len(v) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, v in files.items()
        )
    ):
        raise ValueError("Invalid files")
    changes = data["changes"]
    if (
        set(changes) != set(METHODS)
        or changes["protected"] != changes["opposite"]
        or any(
            not 0 < n <= 24 * LIMIT or not 0 < v < math.inf for n, v in changes.values()
        )
    ):
        raise ValueError("Invalid weight cost")
    scores = data["scores"]
    if (
        set(scores) != {"matched", "project", *METHODS}
        or any(
            len(v) != len(SIZES) or not all(0 <= x < math.inf for x in v)
            for v in scores.values()
        )
        or any(scores["project"][1:])
    ):
        raise ValueError("Invalid measurements")
    for key, n in (("protected", len(SIZES)), ("unprotected", 2)):
        if sum(v * v for v in scores[key][:n]) >= scores["project"][0] ** 2:
            raise ValueError("Fit failed its own objective")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Protection study changed")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import bit_tensors

    cfg = config()
    if checksum(f.PARENT) != cfg["parent"]:
        raise ValueError("Changed reference")
    data = measure(bit_tensors.library(), cfg)
    validate(cfg, data)
    if (
        cfg != config()
        or checksum(f.PARENT) != cfg["parent"]
        or any(checksum(path(k)) != v for k, v in data["files"].items())
    ):
        raise ValueError("Changed study")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", data["scores"])


if __name__ == "__main__":
    run()
