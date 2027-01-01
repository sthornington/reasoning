"""Prepare output-vector contrasts without labels or held activations."""

import math
import struct
from pathlib import Path

import dense_scale_verdict_native as n
from binding_portable import checksum

v, d, w, j = n.v, n.d, n.w, n.j
ROOT = v.ROOT / "axes"
SCRIPT = Path(__file__)
READY = ROOT / "directions.json"
VEC = struct.Struct(f"<{d.f.W}f")
STEP = 0.5


def config():
    return {
        "source": checksum(SCRIPT),
        "pairs": [list(x) for x in n.PAIRS],
        "ref": d.deployment(w.ZERO)[1],
    }


def checked(file=READY):
    doc = j.c.load(file, config())
    if len(doc) != 4 or any(
        len(x) != d.f.W or not math.isclose(sum(a * a for a in x), 1, abs_tol=1e-6)
        for x in doc
    ):
        raise ValueError("Invalid token directions")
    return doc


def build():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    gg = bit_tensors.library()
    _, ref, paths = d.deployment(w.ZERO)
    d.tr.r.t.a.verify(ref, paths)
    ts = {x.name: x for x in gg.GGUFReader(str(paths[0])).tensors}
    if "output.weight" in ts:
        raise ValueError("Expected tied output")
    t = ts["token_embd.weight"]
    rows = (
        gg.quants.dequantize(t.data[0, 0, np.asarray(n.PAIRS).ravel()], t.tensor_type)
        .reshape(4, 2, -1)
        .astype(float)
    )
    delta = (rows[:, 0] - rows[:, 1]) * ts["output_norm.weight"].data.reshape(
        -1
    ).astype(float)
    axes = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    if np.linalg.matrix_rank(axes) != 4:
        raise ValueError("Coincident token axes")
    d.tr.r.t.a.verify(ref, paths)
    j.c.save(READY, config(), axes.tolist(), checked)


def job():
    from campaign import Work

    return Work(
        "verdict-directions",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--scale-verdict-axes"),
        (d.READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
