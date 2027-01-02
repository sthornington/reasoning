"""Write a product or a direct readout into matched pairs of existing SwiGLU units."""

import ctypes
from pathlib import Path

import dense_reasoning_binding_trace as capture

SCRIPT = Path(__file__)
d, k, t = capture.d, capture.k, capture.t
W = k.p.W
H = k.r.WIDTH
PRODUCT, DIRECT, SLOT, NEGATIVE, MUTE = ARMS = (
    "clause-product",
    "exit-linear",
    "clause-only",
    "flipped-order",
    "mute-sixteen",
)
FACTOR = 4.0
MARGIN = 5.0
COST = 0.15
COUNT = 16
Q4 = 144


def quantize(rows):
    """Use the same llama.cpp library as inference, including on a vector residual."""
    import numpy as np

    x = np.ascontiguousarray(rows, dtype=np.float32)
    if x.shape != (len(x), W) or not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid input weights")
    packed = np.empty((len(x), W // 256, Q4), dtype=np.uint8)
    op = ctypes.CDLL(str(k.p.LIB)).ggml_quantize_chunk
    op.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    op.restype = ctypes.c_size_t
    if op(12, x.ctypes.data, packed.ctypes.data, 0, len(x), W, None) != packed.nbytes:
        raise ValueError("Wrong Q4_K row size")
    return packed


def decode(packed):
    import numpy as np

    if packed.dtype != np.uint8 or packed.shape != (len(packed), W // 256, Q4):
        raise ValueError("Expected Q4_K")
    raw = np.ascontiguousarray(packed)
    out = np.empty((len(raw), W), dtype=np.float32)
    op = ctypes.CDLL(str(k.p.LIB)).dequantize_row_q4_K
    op.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    op.restype = None
    op(raw.ctypes.data, out.ctypes.data, out.size)
    if not np.isfinite(out).all():
        raise ValueError("Invalid decoded row")
    return out


def negate(packed):
    """Every Q4_K block has two half-precision scale factors. Negate both."""
    import numpy as np

    copy = packed.copy()
    copy[:, :, [1, 3]] ^= 128
    if not np.array_equal(decode(copy), -decode(packed)):
        raise ValueError("Broken signed pair")
    return copy


def components(rows):
    """Represent each learned direction by two rows, coarse plus residual."""
    import numpy as np

    primary = quantize(rows)
    rem = quantize(rows - decode(primary))
    if np.linalg.norm(rows - decode(primary) - decode(rem)) >= np.linalg.norm(
        rows - decode(primary)
    ):
        raise ValueError("Residual encoding did not help")
    return np.stack([primary, rem], axis=1)


def materialize(a, b):
    """Expand two products into eight mirrored pairs using SiLU(x)-SiLU(-x)=x."""
    import numpy as np

    if a.shape != (2, W) or b.shape != a.shape:
        raise ValueError("Expected two terms")
    gates = components(FACTOR * a)
    up = components(FACTOR * b)
    # Product of (g0 + g1) and (u0 + u1) needs four products.
    g = np.repeat(gates, 2, axis=1).reshape(8, W // 256, Q4)
    u = np.tile(up, (1, 2, 1, 1)).reshape(g.shape)
    return (
        np.stack((g, negate(g)), axis=1).reshape(COUNT, W // 256, Q4),
        np.repeat(u, 2, axis=0),
    )


def activation(x, gate, up):
    import numpy as np

    g, u = x @ decode(gate).T, x @ decode(up).T
    if not np.allclose(g[:, ::2], -g[:, 1::2]) or not np.allclose(
        u[:, ::2], u[:, 1::2]
    ):
        raise ValueError("Mismatched neurons")
    swiglu = g * u / (1 + np.exp(-np.clip(g, -70, 70)))
    if not np.allclose(
        swiglu[:, ::2] - swiglu[:, 1::2], g[:, ::2] * u[:, ::2], atol=1e-5
    ):
        raise ValueError("Invalid gated contribution")
    return swiglu


def holdouts(x):
    """Fit each readout without either signal word in the test room."""
    import numpy as np

    colors = d.inventory()
    room, targets = d.labels(colors)
    goal, position = targets[:, :2].T
    order = goal * position
    targets = np.column_stack((goal, position, order))
    gram = d.kernel(x)
    out = np.full(targets.shape, np.nan)
    for i, keep in d.folds(colors, d.WORDS):
        train, test = np.isin(room, keep), room == i
        a = gram[train][:, train]
        a[np.diag_indices_from(a)] += d.RIDGE
        out[test] = gram[test][:, train] @ np.linalg.solve(a, targets[train])
    y, p, o = out.T
    return {
        "position": d.score(p, position),
        "order": d.score(o, order),
        "direct": d.score(y, goal),
        "product": d.score(p * o, goal),
    }


def inputs():
    """The 48 original exits are duplicates, never simultaneous anchors."""
    import numpy as np

    capture.checked()
    data = np.fromfile(capture.DATA, dtype="<f4").reshape(capture.N, W)
    keys = {}
    for j, row in enumerate(capture.sequences()):
        i = keys.setdefault(tuple(row), j)
        if i != j and not np.array_equal(data[i], data[j]):
            raise ValueError("The same sequence produced a different gate input")
    indices = list(keys.values())
    if len(indices) != 1584 or indices[: t.EXIT] != list(range(t.EXIT)):
        raise ValueError("Different protection set")
    x = data[indices].astype(np.float64)
    raw = [
        np.fromfile(file, dtype="<f4").reshape(n, d.c.width())
        for file, n in ((t.DATA, t.N), (d.c.DATA, d.c.t.STEPS))
    ]
    # Only incoming activations are shared with the earlier training run.
    feature = np.concatenate([v[:, :H] for v in raw])[indices]
    z = raw[0][:, H : H + W].astype(np.float64)
    rms = np.sqrt((z**2).mean(1) + k.base.EPS)
    _, gap = d.features()
    return x, feature, rms, gap


def fit(x, gap):
    """Bind two independently learned bits. All non-exit anchors target zero."""
    import numpy as np

    if x.shape != (t.EXIT + 1200, W) or gap.shape != (t.EXIT,):
        raise ValueError("Missing inputs")
    _, labels = d.labels(d.inventory())
    y, pos = labels[:, :2].T
    # Estimate the old preference independently of each proposed replacement.
    target = np.column_stack((y, pos, y * pos, np.ones(len(y)), gap / MARGIN))
    design = x.copy()
    design[t.EXIT :] *= COST**0.5
    gram = design @ design.T
    gram[np.diag_indices_from(gram)] += d.RIDGE * np.median(np.diag(gram)[: t.EXIT])
    rhs = np.zeros((len(gram), 5))
    rhs[: t.EXIT] = target
    weights = np.linalg.solve(gram, rhs).T @ design
    if not np.isfinite(weights).all():
        raise ValueError("Invalid fit")
    return weights


def terms(weights, arm):
    """Second product subtracts the same predicted old score in every edit."""
    import numpy as np

    goal, position, order, one, old = weights
    a, b = {
        PRODUCT: (position, order),
        SLOT: (position, one),
        NEGATIVE: (position, -order),
        DIRECT: (goal, one),
    }[arm]
    return np.stack((a, old)), np.stack((b, one))


def select(feature):
    """Choose a common set of quiet channels on all 1,584 input states."""
    import numpy as np

    if feature.shape != (1584, H) or not np.isfinite(feature).all():
        raise ValueError("Unexpected feature matrix")
    peak = np.abs(feature).max(0)
    return np.sort(np.argsort(peak, kind="stable")[:COUNT])


def outputs(step, head, dual, idx, scale):
    """Return opposing A and B changes on the fixed grid for both products."""
    import numpy as np

    order = np.repeat([1, -1], COUNT // 2) * np.tile([1, -1], COUNT // 2)
    strength = scale * MARGIN / (2 * FACTOR**2)
    desired = np.column_stack((order, -order)) * strength
    base = np.zeros((W, COUNT), dtype=np.int8)
    coarse = k.f.encode(desired, step, base, head, dual, idx)
    polished = k.f.polish(coarse, step, base, head[idx], desired)
    effective = (polished * step).T @ head[idx].T
    if not np.allclose(effective, desired, atol=0.001):
        raise ValueError("Misaligned packed outputs")
    return polished
