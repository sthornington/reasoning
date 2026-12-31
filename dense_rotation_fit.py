"""Fold the equivalent-question activation change into two native Q3 rows."""

import math
import sys
from pathlib import Path

import dense_rotation_cases as data
from binding_portable import checksum
from width_study import read

donor, cap = data.donor, data.donor.cap
FILES, prior, c = donor.FILES, donor.prior, donor.c
BASE, MEANING, WORD, ROUND, RESET = ("paired", "align", "word", "round", "restore")
RULES = (MEANING, WORD, ROUND)
ARMS = (*RULES, RESET)
N = data.probe.N


def marker(k):
    if k not in FILES:
        raise ValueError("Wrong layout")
    return data.ROOT / "gates" / k / "fit.json"


def model(k, arm):
    if arm in (BASE, RESET):
        return donor.model(k)
    if arm not in RULES:
        raise ValueError("Wrong arm")
    return marker(k).parent / (arm + ".gguf")


def path(k, arm):
    model(k, arm)
    return donor.path(k, donor.PRODUCT)


def config(k):
    return {
        "study": checksum(Path(__file__)),
        "donor": donor.config(k),
        "origin": read(donor.marker(k))["digest"],
        "training": read(data.panel(data.TRAIN).READY)["digest"],
        "state": read(data.capture().study().stage(k).marker(k))["digest"],
    }


def targets(half, n):
    import numpy as np

    if half.shape != (n,) or n < N or not np.isfinite(half).all():
        raise ValueError("Unexpected contrast")
    labels = np.zeros((n, 2))
    idx = np.arange(N).reshape(-1, 4)[:, 2:].ravel()
    for j, bit in enumerate((3, 2)):
        labels[idx, j] = half[idx ^ bit] - half[idx]
    return labels


def checked(k, path0=None):
    doc = c.load(path0 or marker(k), config(k))
    base = donor.checked(k)
    orig = base["edits"][donor.PRODUCT]
    if set(doc["edits"]) != set(RULES) or doc["indices"] != base["indices"][:2]:
        raise ValueError("Missing matched variants")
    for arm, e in doc["edits"].items():
        if (
            e["model"] != checksum(model(k, arm))
            or e["adapter"] != checksum(path(k, arm))
            or any(e[q] != orig[q] for q in ("bytes", "parameters", "adapter"))
            or e["bytes"] != model(k, arm).stat().st_size + path(k, arm).stat().st_size
            or not 0 <= e["agree"] <= N // 2
            or not 0 <= e["same"] <= N // 2
            or any(not math.isfinite(e[q]) or e[q] < 0 for q in ("mean", "guard"))
        ):
            raise ValueError("Altered deployment")
    return doc


def run(k):
    import numpy as np

    import bit_tensors

    if marker(k).exists():
        return checked(k)
    cfg = config(k)
    gg = bit_tensors.library()
    src = donor.model(k)
    base = donor.checked(k)
    original = base["edits"][donor.PRODUCT]
    selected = base["indices"][:2]
    capture = data.capture()
    trace = capture.study().stage(k)
    doc = capture.checked(k)
    info, (joint, adapter) = trace.prior.pack.verify(k)
    width = info["widths"][-1]
    old, z, r, cut = donor.history(k, width)
    if old["tokens"] != doc["tokens"]:
        raise ValueError("Changed vocabulary")
    raw = np.fromfile(
        trace.trace(k), dtype="<f4", count=N * (width + donor.DIM)
    ).reshape(N, -1)
    z = np.vstack([raw[:, :width], z])
    r = np.vstack([raw[:, width:], r])

    def tables(file):
        return {v.name: v for v in gg.GGUFReader(str(file)).tensors}

    prefix = "blk.25.ffn_"
    down = donor.unpack(gg, tables(joint)[prefix + "down.weight"])
    mats = {key: t.data for key, t in tables(adapter).items()}
    state = donor.reconstruct(gg, k, z, r, down, mats, cut + N)
    t = tables(src)
    gate = t[prefix + "gate.weight"]
    norm = t[prefix + "norm.weight"].data.ravel()
    if int(gate.tensor_type) != 11 or np.any(norm == 0):
        raise ValueError("Wrong quantization")
    physical = donor.unpack(gg, gate)[selected].astype(float)
    pre = state * norm
    inputs = pre @ physical.T
    half = (inputs[:, 0] - inputs[:, 1]) / 2
    vectors = donor.ridge(state, targets(half, len(state)))
    writer = cap.parent.isolated(donor)
    writer.N = 2
    idx = np.arange(N).reshape(-1, 4)[:, 2:].ravel()
    marker(k).parent.mkdir(parents=True, exist_ok=True)
    edits = {}
    for arm, delta in zip(RULES, (*vectors, np.zeros_like(vectors[0])), strict=True):
        rows = physical + np.stack((delta, -delta)) / norm
        buf = writer.quantize(rows)
        if gate.data.nbytes != width * buf.shape[1]:
            raise ValueError("Wrong Q3 row extent")
        replacements = {
            int(gate.data_offset) + int(i) * len(b): b.tobytes()
            for i, b in zip(selected, buf, strict=True)
        }
        sha = donor.writer.copy_changed(src, model(k, arm), replacements)
        fresh = tables(model(k, arm))[prefix + "gate.weight"]
        if not np.array_equal(fresh.data.reshape(width, -1)[selected], buf):
            raise ValueError("Wrong gate bytes")
        new = pre @ donor.unpack(gg, fresh)[selected].T
        contrast = (new[:, 0] - new[:, 1]) / 2
        # Agreement with the matched ordinary gate is measured without consulting answer labels.
        edits[arm] = {
            "bytes": original["bytes"],
            "parameters": original["parameters"],
            "adapter": original["adapter"],
            "model": sha,
            "agree": int((contrast[idx] * half[idx ^ 3] > 0).sum()),
            "same": int((contrast[idx ^ 2] * half[idx ^ 2] > 0).sum()),
            "mean": float(np.abs(new.mean(axis=1) - inputs.mean(axis=1)).max()),
            "guard": float(np.abs(contrast[N:] - half[N:]).max()),
        }
        print(
            k,
            arm,
            *(edits[arm][q] for q in ("agree", "same", "mean", "guard")),
            flush=True,
        )
    c.save(
        marker(k), cfg, {"indices": selected, "edits": edits}, lambda p: checked(k, p)
    )


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            "rotation-fit-" + k,
            marker(k),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--rotation-fit", k),
            (donor.marker(k), data.capture().study().stage(k).marker(k)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
