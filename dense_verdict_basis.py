"""Preserve one readout exactly before rounding, sort orthogonal writes by energy."""

import math
import sys
from itertools import pairwise
from pathlib import Path

import dense_deliberation_fit as f
from binding_portable import checksum
from width_study import read

d, b, c = f.d, f.b, f.c
DROP, LONG, SHORT, SHUFFLE, WRONG, RESET = ARMS = (
    "remove",
    f.LONG,
    f.SHORT,
    f.SHUFFLE,
    "wrong",
    "restore",
)
WRITES = ARMS[:-1]
ROOT = d.ROOT / "basis"


def marker(k):
    return ROOT / k / "sorted.json"


def path(k, arm):
    if k not in d.FILES or arm not in WRITES:
        raise ValueError("Wrong basis edit")
    return ROOT / k / (arm + ".gguf")


def split(first, second, head, features):
    import numpy as np

    h = head / np.linalg.norm(head)
    # Sort only the part perpendicular to the protected readout.
    projected = second - np.outer(h, h @ second)
    q, r = np.linalg.qr(projected, mode="reduced")
    response = (features @ first.T) @ r.T
    _, singular, axes = np.linalg.svd(response, full_matrices=False)
    if singular.shape != (4,) or not singular[-1] > 1e-10 * singular[0]:
        raise ValueError("Expected four active directions")
    side = q @ axes.T
    if not np.allclose(h @ side, 0, atol=1e-10):
        raise ValueError("Unprotected readout")
    energy = singular**2
    return h, side, energy / np.sum(energy)


def aligned(first, second, head, basis, w, arm):
    import numpy as np

    if arm not in WRITES:
        raise ValueError("Invalid rule")
    h, side, energy = basis
    discard = 0 if arm == WRONG else 3
    cols = np.column_stack((np.delete(side, discard, axis=1), h))
    rows = (cols.T @ second) @ first
    target = (
        np.zeros(first.shape[1]) if arm == DROP else w[LONG if arm == WRONG else arm]
    )
    rows[-1] += target / (2 * np.linalg.norm(head))
    desired = 2 * (head @ second) @ first + target
    if not np.allclose(2 * (head @ cols) @ rows, desired, atol=1e-9, rtol=1e-9):
        raise ValueError("Readout constraint failed")
    scale = np.sqrt(np.linalg.norm(rows, axis=1))
    if not np.all(scale > 0):
        raise ValueError("Inactive factor")
    a, z = (v.astype("<f2") for v in (rows / scale[:, None], cols * scale))
    if not all(np.isfinite(v).all() for v in (a, z)):
        raise ValueError("Rounding overflow")
    error = (2 * (head @ z.astype(float))) @ a.astype(float) - desired
    return a, z, float(energy[discard]), error


def cfg(k):
    return {
        "driver": checksum(Path(__file__)),
        "prior": read(f.marker(k))["digest"],
        "trainer": f.config(k),
        "rule": list(WRITES),
    }


def checked(k, file=None):
    data = c.load(file or marker(k), cfg(k))
    parent = read(d.marker(k))["config"]
    energy = data["energy"]
    if (
        set(data["files"]) != set(WRITES)
        or len(energy) != 4
        or not all(a >= b > 0 for a, b in pairwise(energy))
        or not math.isclose(sum(energy), 1)
    ):
        raise ValueError("Invalid basis")
    for arm, item in data["files"].items():
        dst = path(k, arm)
        if (
            item["adapter"] != checksum(dst)
            or item["omitted"] != energy[0 if arm == WRONG else -1]
            or item["bytes"] != parent["bytes"]
            or item["parameters"] != parent["parameters"]
            or item["adapter_bytes"] != dst.stat().st_size
            or item["model"] != parent["model"]
            or not all(
                math.isfinite(v) and v >= 0
                for v in [item["max_error"], item["norm_error"], *item["estimate"]]
            )
        ):
            raise ValueError("Unmatched edits")
    return data


def build(k):
    import numpy as np

    import bit_tensors
    from rule_vote_rank import save_adapter

    out = marker(k)
    if out.exists():
        return checked(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    original = f.checked(k)
    source, (model, adapter) = d.base(k)
    capture = d.checked(k)
    examples = list(b.cases.cases())[: d.TRAIN]
    labels = f.targets(examples, b.checked(b.TEACHER)[1]["trials"])
    gg = bit_tensors.library()
    weights = {v.name: v for v in gg.GGUFReader(str(model)).tensors}
    if "output.weight" in weights:
        raise ValueError("Wrong vocabulary matrix")
    emb = weights["token_embd.weight"]
    pair = gg.dequantize(
        emb.data.reshape(131072, -1)[[b.n.YES, b.n.NO]], emb.tensor_type
    ).astype(float)
    head = (pair[0] - pair[1]) * weights["output_norm.weight"].data.ravel()
    parent = gg.GGUFReader(str(adapter))
    mats = {v.name: v.data for v in parent.tensors}
    first, second = (mats[v].astype(float) for v in (f.A, f.B))
    width = d.width(k)
    raw = (
        np.fromfile(d.trace(k), dtype="<f4")
        .reshape(d.COUNT, width + d.DIM)
        .astype(float)
    )
    x, y = raw[:, :width], raw[:, width:]
    scale = np.sqrt(np.mean(y**2, axis=1) + 1e-5)
    normalized = x / scale[:, None]
    margin = np.array([s[0] - s[1] for _, _, s in capture["scores"]])
    w = f.regress(x, scale, margin, labels)
    coeff, free = f.directions(head, second)
    # The independent reference must reproduce its actual stored factors.
    a, z = f.update(first, second, w, coeff, free, f.FREE)
    reference = gg.GGUFReader(str(f.path(k, f.FREE)))
    old = {v.name: v.data for v in reference.tensors}
    if not (np.array_equal(a, old[f.A]) and np.array_equal(z, old[f.B])):
        raise ValueError("Changed regression")
    basis = split(first, second, head, normalized)
    current = 2 * (normalized @ first.T) @ second.T
    results = {}
    for arm in WRITES:
        a, z, lost, error = aligned(first, second, head, basis, w, arm)
        destination = path(k, arm)
        save_adapter(gg, destination, {**mats, f.A: a, f.B: z}, len(mats))
        estimate = f.summary(a, z, normalized, current, head, margin, labels[LONG])
        if (
            destination.stat().st_size != adapter.stat().st_size
            or a.shape != first.shape
            or z.shape != second.shape
        ):
            raise ValueError("Wrong size")
        results[arm] = {
            "model": source["model"],
            "adapter": checksum(destination),
            "bytes": model.stat().st_size + destination.stat().st_size,
            "parameters": source["parameters"],
            "adapter_bytes": destination.stat().st_size,
            "omitted": lost,
            "norm_error": float(np.linalg.norm(error)),
            "max_error": float(np.max(np.abs(normalized @ error))),
            "estimate": estimate,
        }
        print(k, arm, lost, estimate, flush=True)
    if (checksum(model), checksum(adapter)) != (
        source["model"],
        source["adapter"],
    ) or original != f.checked(k):
        raise ValueError("Parent changed")
    data = {"energy": basis[2].tolist(), "files": results}
    c.save(out, cfg(k), data, lambda file: checked(k, file))


def jobs():
    from campaign import Work

    for k in d.FILES:
        yield Work(
            "reserve-verdict-" + k,
            marker(k),
            ("./run-block-cut", "--verdict-basis", k),
            (f.marker(k),),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build(sys.argv[1])
