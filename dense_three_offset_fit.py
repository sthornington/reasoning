"""Distill the opposite-premise contrast into the four existing block-13 up rows."""

import math
from pathlib import Path

import dense_three_offset_trace as trace
from binding_portable import checksum
from width_study import read

logic, data, t = trace.logic, trace.data, trace.t
SCRIPT = Path(__file__)
w = t.b.g.w
READY = trace.ROOT / "weights.json"
BASE, EDIT, MIRROR, RESET = ORDER = ("matched", "centered", "reflected", "restore")
EDITS = (EDIT, MIRROR)
RIDGES = (0.0001, 0.01, 1.0)
READERS = ("signal", "premise")


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(trace.SCRIPT),
        "capture": read(trace.READY)["digest"],
        "panel": read(data.READY)["digest"],
        "control": logic.compact.deployment()[1],
        "ridges": list(RIDGES),
        "readers": list(READERS),
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown adapter")
    return trace.ROOT / (arm + ".lora.gguf")


def pairs(qs):
    import numpy as np

    other = np.full(len(qs), -1, dtype=int)
    folds = np.full(len(qs), -1, dtype=int)
    index = {(q.group, q.code, q.direction, q.side): i for i, q in enumerate(qs)}
    for i, q in enumerate(qs):
        other[i] = index[q.group, q.code, q.direction, 1 - q.side]
        folds[i] = int(q.group.split("-")[-1])
    idx = np.arange(len(qs))
    if (
        len(index) != len(qs)
        or not np.array_equal(other[other], idx)
        or np.any(other == idx)
        or not np.array_equal(folds[other], folds)
        or set(folds) != set(range(8))
    ):
        raise ValueError("Unmatched or leaking pairs")
    return other, folds


def summarize(pred, desired, other):
    import numpy as np

    ok = (pred * desired) > 0
    pairs = int(np.sum(ok & ok[other]) // 2)
    return [pairs, int(ok.sum()), float(np.sqrt(np.mean((pred - desired) ** 2)))]


def solve(x, up, slope, signal, other, folds, ridges=RIDGES):
    """Use paired membership without looking at either task answer."""
    import numpy as np

    if (
        x.ndim != 2
        or up.shape != slope.shape
        or slope.shape != signal.shape
        or signal.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.array_equal(other[other], np.arange(len(x)))
        or np.any(other == np.arange(len(x)))
        or np.any(folds[other] != folds)
        or min(ridges) <= 0
    ):
        raise ValueError("Invalid calibration")
    desired = (signal - signal[other]) / 2
    scores = [summarize(signal, desired, other)]
    best = None
    for method in READERS:
        if method == "signal":
            design = x * slope[:, None]
            target = desired - signal
            factor = 1
        else:
            design = x
            target = -(up + up[other]) / 2
            factor = slope
        gram = design @ design.T
        for ridge in ridges:
            estimates = np.full(len(signal), np.nan)
            for k in sorted(set(folds)):
                train = folds != k
                sub = gram[train][:, train]
                sub.flat[:: len(sub) + 1] += ridge * sub.trace() / len(sub)
                estimates[~train] = gram[~train][:, train] @ np.linalg.solve(
                    sub, target[train]
                )
            result = summarize(signal + factor * estimates, desired, other)
            if not math.isfinite(result[-1]):
                raise ValueError("Invalid predictions")
            scores.append(result)
            criterion = (result[0], -result[2])
            if best is None or criterion > best[0]:
                best = (criterion, len(scores) - 1, method, ridge)
    _, pick, method, ridge = best
    design = x * slope[:, None] if method == "signal" else x
    target = desired - signal if method == "signal" else -(up + up[other]) / 2
    gram = design @ design.T
    gram.flat[:: len(gram) + 1] += ridge * gram.trace() / len(gram)
    return design.T @ np.linalg.solve(gram, target), scores, pick


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    adapter = logic.compact.deployment()[2][1]
    src = adapter.read_bytes()
    start = doc["offset"]
    end = start + 8 * w.W
    if (
        not 0 < start < end <= len(src)
        or set(doc["files"]) != set(EDITS)
        or len({cfg["control"]["adapter"], *doc["files"].values()}) != 3
        or set(doc["metrics"]) != set(EDITS)
        or len(doc["scores"]) != 1 + len(RIDGES) * len(READERS)
        or not 0 < doc["pick"] < len(doc["scores"])
    ):
        raise ValueError("Incomplete offset fit")
    for arm, sha in doc["files"].items():
        content = path(arm).read_bytes()
        if (
            sha != checksum(path(arm))
            or len(content) != len(src)
            or content[:start] != src[:start]
            or content[end:] != src[end:]
        ):
            raise ValueError("Modified another tensor")
    for both, agree, rms in [*doc["scores"], *doc["metrics"].values()]:
        if not (0 <= 2 * both <= agree <= trace.N and 0 <= rms and math.isfinite(rms)):
            raise ValueError("Invalid self-distillation score")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unexpected file")
    n, ref, files, v = logic.compact.deployment()
    if arm in (BASE, RESET):
        return n, ref, files, v
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    _, ref, files, _ = logic.compact.deployment()
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    tensors = {a.name: a for a in gg.GGUFReader(str(files[1])).tensors}
    selected = np.asarray(
        t.b.VECTOR.unpack_from(logic.fit.path(logic.MODEL).read_bytes())[:4]
    )
    select = tensors[w.U + w.B].data
    old = tensors[w.U + w.A]
    offset = int(old.data_offset)
    src = files[1].read_bytes()
    if (
        not np.array_equal(select[selected], np.eye(4))
        or np.count_nonzero(select) != 4
        or old.data.shape != (4, w.W)
        or old.data.dtype != np.dtype("<f2")
        or src[offset : offset + 8 * w.W] != old.data.tobytes()
        or float(
            gg.GGUFReader(str(files[1])).fields[gg.Keys.Adapter.LORA_ALPHA].contents()
        )
        != 2
    ):
        raise ValueError("Unrecognized rank-four projection")
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float)
        for a in gg.GGUFReader(str(files[0])).tensors
        if a.name == w.N
    )
    raw = (
        np.fromfile(trace.checked(), dtype="<f4", count=trace.N * (w.W + 12))
        .reshape(trace.N, -1)
        .astype(float)
    )
    x, up, gate, active = np.split(raw, [w.W, w.W + 4, w.W + 8], axis=1)
    z = x / scale
    silu = gate * np.exp(-np.logaddexp(0.0, -gate))
    if not np.allclose(active, silu * up, atol=2e-4, rtol=2e-4) or not np.allclose(
        np.linalg.norm(z, axis=1), 1, atol=0.01
    ):
        raise ValueError("Activation computation not reproduced")
    signs = np.array([1, 1, -1, -1])
    signal = active @ signs
    slope = silu @ signs
    other, folds = pairs(data.questions(data.TRAIN))
    correction, scores, pick = solve(z, up.mean(axis=1), slope, signal, other, folds)
    print("Held-out signed agreement", scores, "pick", pick, flush=True)
    metrics, hashes = {}, {}
    for arm in EDITS:
        delta = (1 if arm == EDIT else -1) * correction
        updated = (old.data.astype(float) + 2 * delta / scale).astype("<f2")
        path(arm).write_bytes(
            src[:offset] + updated.tobytes() + src[offset + updated.nbytes :]
        )
        hashes[arm] = checksum(path(arm))
        saved = next(
            a.data for a in gg.GGUFReader(str(path(arm))).tensors if a.name == w.U + w.A
        )
        change = (saved.astype(float) - old.data.astype(float)) / 2
        error = np.linalg.norm(change * scale - delta, axis=1) / np.linalg.norm(delta)
        if (
            not np.array_equal(updated, saved)
            or not np.isfinite(error).all()
            or error.max() > 0.05
        ):
            raise ValueError("Excessive rank-four rounding error")
        predicted = signal + ((x @ change.T) * silu) @ signs
        metrics[arm] = summarize(predicted, (signal - signal[other]) / 2, other)
    result = {
        "files": hashes,
        "metrics": metrics,
        "scores": scores,
        "pick": pick,
        "offset": offset,
    }
    t.j.c.save(READY, cfg, result, checked)
    print("Verified edited up rows", metrics, flush=True)


def job():
    from campaign import Work

    return Work(
        "reason-offset-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--reason-offset-fit",
        ),
        (trace.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
