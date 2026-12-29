"""Fit the earlier signed gate on paired inputs and edit only existing Q4_K codes."""

import math

import rule_boundary_report as report
from binding_portable import checksum
from channel_transfer import write_file
from inquiry import write
from skills_probe import digest
from width_study import read

r = report.r
ROOT = r.ROOT / "static"
DONE = ROOT / "fit.json"
PARENT = r.model.path("project")
METHODS = ("matched", "reverse", "flip")
RIDGE = r.b.a.RIDGE


def job():
    from campaign import Work

    return Work(
        "rule-time-gate",
        DONE,
        ("./torch-run", "rule_time_gate.py"),
        tuple(r.marker(p) for p in r.TRAIN),
    )


def path(k):
    if k not in METHODS:
        raise ValueError("Unknown temporal fit")
    return ROOT / (k + ".gguf")


def config():
    with r.trial.mix.source_snapshot():
        parent = r.model.checked()["files"]["project"]
        spec = read(r.model.DONE)["config"]
        train = {}
        for panel in r.TRAIN:
            data = r.checked(panel)
            meta = read(r.marker(panel))["config"]
            if (
                meta["model"] != parent
                or meta["rows"] != spec["rows"]
                or not meta["teacher"]
            ):
                raise ValueError("Wrong training parent or rows")
            train[panel] = [data["states"], meta["teacher"]]
    return {
        "version": 1,
        "parent": parent,
        "train": train,
        "ridge": RIDGE,
        "methods": list(METHODS),
        **{k: spec[k] for k in ("rows", "bytes", "parameters")},
    }


def observations(cfg):
    import numpy as np

    batches = []
    for panel in r.TRAIN:
        states = report.activations(panel)
        pairs = cfg["train"][panel][1]
        ids = [2 * i + j for i in pairs for j in (0, 1)]
        batches.append(
            [
                np.stack(states[stage][i])[ids].astype(np.float64)
                for stage in ("empty", "after")
                for i in (0, 1)
            ]
        )
    return tuple(np.concatenate(v) for v in zip(*batches, strict=True))


def signed(g):
    if g.ndim != 2 or g.shape[1] != 24:
        raise ValueError("Incomplete signed rows")
    return (g[:, :12] - g[:, 12:]).mean(axis=1) / 2


def targets(before, after):
    import numpy as np

    if before.shape != after.shape or not len(before) or len(before) % 2:
        raise ValueError("Invalid gate pairs")
    old = signed(before)
    now = signed(after)
    return np.stack([old - now, old[np.arange(len(old)) ^ 1] - now], axis=1)


def solve(x0, g0, x1, g1):
    import numpy as np

    y = targets(g0, g1)
    if x0.shape != x1.shape or x0.ndim != 2 or len(x0) != len(y):
        raise ValueError("Mismatched time points")
    x = np.vstack((x1, x0)).astype(np.float64)
    gram = x @ x.T
    ridge = RIDGE * gram.diagonal().mean()
    if not 0 < ridge < math.inf:
        raise ValueError("Degenerate training features")
    gram += ridge * np.eye(len(gram))
    delta = x.T @ np.linalg.solve(gram, np.vstack((y, np.zeros_like(y))))
    if not np.isfinite(delta).all() or not (np.linalg.norm(delta, axis=0) > 0).all():
        raise ValueError("Invalid solution")
    return delta


def codes(blocks):
    import numpy as np

    if blocks.dtype != np.uint8 or blocks.ndim != 3 or blocks.shape[-1] != 144:
        raise ValueError("Invalid Q4_K layout")
    packed = blocks[:, :, 16:].reshape(len(blocks), -1, 1, 32)
    return (
        ((packed >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & 15)
        .reshape(len(blocks), -1)
        .astype(np.int16)
    )


def replace(blocks, values):
    if (
        codes(blocks).shape != values.shape
        or values.dtype.kind not in "iu"
        or values.min() < 0
        or values.max() > 15
    ):
        raise ValueError("Invalid four-bit codes")
    out = blocks.copy()
    v = values.reshape(len(blocks), -1, 4, 2, 32)
    out[:, :, 16:] = (v[:, :, :, 0] | (v[:, :, :, 1] << 4)).reshape(
        len(blocks), -1, 128
    )
    return out


def steps(q, unit, delta):
    """Take the best single available signed step per input coordinate per round."""
    import numpy as np

    if (
        q.ndim != 2
        or len(q) != 24
        or q.shape != unit.shape
        or delta.shape != (q.shape[1],)
        or not np.isfinite(delta).all()
        or not np.isfinite(unit).all()
    ):
        raise ValueError("Invalid discrete gate geometry")
    sign = np.repeat([1, -1], 12)[:, None]
    residual = delta.copy() * 24
    available = (q > 0) & (q < 15) & (unit > 0)
    change = np.zeros_like(q, dtype=np.int16)
    col = np.arange(len(delta))
    for _ in range(24):
        error = np.where(available, np.abs(np.abs(residual) - unit), np.inf)
        best = error.argmin(0)
        valid = error[best, col] < np.abs(residual)
        if not valid.any():
            break
        at = best[valid], col[valid]
        move = np.sign(residual[valid])
        change[at] = sign[best[valid], 0] * move
        available[at] = False
        residual[valid] -= move * unit[at]
    if not np.allclose(signed((unit * change).T), delta - residual / 24, atol=1e-12):
        raise ValueError("Inconsistent discrete solution")
    return change


def errors(inputs, shift):
    import numpy as np

    x0, g0, x1, g1 = inputs
    goal = targets(g0, g1)

    def rms(v):
        return float(np.sqrt((v * v).mean()))

    return [rms(x1 @ shift - goal[:, 0]), rms(x1 @ shift - goal[:, 1]), rms(x0 @ shift)]


def export(gg, cfg):

    inputs = observations(cfg)
    delta = solve(*inputs)

    def propose(q, unit):
        matched = steps(q, unit, delta[:, 0])
        return {
            "matched": matched,
            "reverse": -matched,
            "flip": steps(q, unit, delta[:, 1]),
        }

    return write_updates(
        gg, cfg, propose, path, lambda diff: errors(inputs, signed(diff.T))
    )


def write_updates(gg, cfg, propose, locate, measure, *, projection=0, parent=PARENT):
    """Export exact changes on the same Project grid and score the reloaded rows."""
    import numpy as np

    ids = cfg["rows"]
    r.b.p.spans(ids[0] // 256, ids, r.b.WIDTH)
    if projection not in (0, 1):
        raise ValueError("Expected four-bit gate or up rows")
    source = gg.GGUFReader(str(parent))
    tensor = r.b.p.values(source)[projection]
    stride = 12 * 144
    blocks = tensor.data.reshape(r.b.WIDTH, 12, 144)[ids].copy()

    def decode(v):
        return gg.dequantize(v.reshape(len(ids), stride), tensor.tensor_type).astype(
            np.float64
        )

    q = codes(blocks)
    original = decode(blocks)
    zero = decode(replace(blocks, np.zeros_like(q)))
    unit = decode(replace(blocks, np.ones_like(q))) - zero
    if not np.array_equal(original, unit * q + zero) or not np.array_equal(
        replace(blocks, q), blocks
    ):
        raise ValueError("Decoder disagreement")
    updates = propose(q, unit)
    scores = {"project": measure(np.zeros_like(original))}
    files = {}
    counts = {}
    for k, update in updates.items():
        edited = replace(blocks, q + update)
        if not np.array_equal(
            replace(edited, codes(edited) - update), blocks
        ) or not np.array_equal(blocks[:, :, :16], edited[:, :, :16]):
            raise ValueError("Irreversible update")
        chunks = {
            int(tensor.data_offset) + i * stride: v.tobytes()
            for i, v in zip(ids, edited, strict=True)
        }
        tmp = locate(k).with_suffix(".verified")
        files[k] = write_file(parent, tmp, chunks)
        if locate(k).exists() and checksum(locate(k)) != files[k]:
            raise ValueError("Existing file differs")
        saved = gg.GGUFReader(str(tmp))
        gate = r.b.p.values(saved)[projection]
        stored = gate.data.reshape(r.b.WIDTH, 12, 144)[ids]
        diff = decode(stored) - original
        if (
            gate.data_offset != tensor.data_offset
            or not np.array_equal(edited, stored)
            or not np.array_equal(diff, update * unit)
            or tmp.stat().st_size != cfg["bytes"]
            or sum(int(t.n_elements) for t in saved.tensors) != cfg["parameters"]
        ):
            raise ValueError("File verification failed")
        tmp.replace(locate(k))
        scores[k] = measure(diff)
        counts[k] = [int(np.count_nonzero(update)), float(np.linalg.norm(diff))]
        print(k, counts[k], scores[k], flush=True)
    return {"files": files, "scores": scores, "changes": counts}


def validate(cfg, data):
    files = data["files"]
    changes = data["changes"]
    if (
        set(files) != set(METHODS)
        or set(changes) != set(METHODS)
        or len({cfg["parent"], *files.values()}) != 4
        or changes["matched"] != changes["reverse"]
        or any(
            len(sha) != 64 or path(k).stat().st_size != cfg["bytes"]
            for k, sha in files.items()
        )
        or any(
            not 0 < n <= 24 * 3072 or not 0 < norm < math.inf
            for n, norm in changes.values()
        )
    ):
        raise ValueError("Wrong static files")
    scores = data["scores"]
    if (
        set(scores) != {"project", *METHODS}
        or scores["project"][-1] != 0
        or any(
            len(v) != 3 or any(not 0 <= x < math.inf for x in v)
            for v in scores.values()
        )
    ):
        raise ValueError("Bad gate measurements")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Gate fit changed")
    validate(doc["config"], doc["data"])
    return doc["data"]


def run():
    import bit_tensors

    cfg = config()
    if checksum(PARENT) != cfg["parent"]:
        raise ValueError("Different parent")
    ROOT.mkdir(parents=True, exist_ok=True)
    data = export(bit_tensors.library(), cfg)
    validate(cfg, data)
    if (
        cfg != config()
        or checksum(PARENT) != cfg["parent"]
        or any(checksum(path(k)) != sha for k, sha in data["files"].items())
    ):
        raise ValueError("Fit inputs or files changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified", data["scores"])


if __name__ == "__main__":
    run()
