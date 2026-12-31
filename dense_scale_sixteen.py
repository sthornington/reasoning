"""Select and repack intact sixteen-coefficient units of a Q3_K projection."""

from pathlib import Path

import dense_scale_pack as parent

f = parent.f
SCRIPT = Path(__file__)
UNIT = 16
NATIVE = f.BLOCK // UNIT
TOTAL = f.GROUPS * NATIVE
KEEP = f.KEEP * NATIVE
DIAGONAL, SOURCE, SORTED, SHUFFLE = ARMS = ("diagonal", "source", "sorted", "shuffle")
SEED = 6205145
RANK = 64


def decode(blocks):
    import numpy as np

    if blocks.dtype != np.uint8 or blocks.ndim != 3 or blocks.shape[-1] != 110:
        raise ValueError("Expected Q3_K rows")
    n, g, _ = blocks.shape
    b = blocks.reshape(-1, 110)

    def unpack(first, width, repeats, bits):
        vals = b[:, first : first + width].reshape(len(b), -1, 1, min(32, width))
        shifts = (np.arange(repeats, dtype="u1") * bits)[None, None, :, None]
        return ((vals >> shifts) & ((1 << bits) - 1)).reshape(n, g * 16, -1)

    codes = unpack(32, 64, 4, 2) | (unpack(0, 32, 8, 1) << 2)
    s = unpack(96, 8, 2, 4) | (unpack(104, 4, 4, 2) << 4)
    scales = s[:, :, 0].astype("i1") - 32
    common = b[:, 108:].copy().view("<f2").reshape(n, g)
    if not np.isfinite(common).all():
        raise ValueError("Invalid common multiplier")
    return codes, scales, common


def encode(codes, scales, common):
    import numpy as np

    n, g = common.shape
    if (
        codes.shape != (n, g * 16, 16)
        or scales.shape != (n, g * 16)
        or codes.dtype != np.uint8
        or np.max(codes) > 7
        or common.dtype != np.dtype("<f2")
        or scales.dtype != np.int8
        or np.min(scales) < -32
        or np.max(scales) > 31
        or not np.isfinite(common).all()
    ):
        raise ValueError("Wrong packed field")
    s = (scales + 32).astype("u1")

    def pack(a, groups, repeats, bits):
        v = a.reshape(n * g, groups, repeats, -1)
        shifts = (np.arange(repeats, dtype="u1") * bits)[None, None, :, None]
        return np.bitwise_or.reduce(v << shifts, axis=2).reshape(n, g, -1)

    return np.concatenate(
        (
            pack(codes >> 2, 1, 8, 1),
            pack(codes & 3, 2, 4, 2),
            pack(s & 15, 1, 2, 4),
            pack(s >> 4, 1, 4, 2),
            np.ascontiguousarray(common).view("u1").reshape(n, g, 2),
        ),
        axis=-1,
    )


def reblock(parts, pick):
    import numpy as np

    codes, scales, common = parts
    if (
        not pick
        or len(pick) % 16
        or len(set(pick)) != len(pick)
        or not 0 <= min(pick) <= max(pick) < scales.shape[1]
    ):
        raise ValueError("Need distinct complete units")
    rows = len(codes)
    d = common[:, np.asarray(pick) // 16].reshape(rows, -1, 16)
    s = scales[:, pick].reshape(rows, -1, 16)
    whole = (d == d[:, :, :1]).all(axis=2)
    levels = d.astype("f") * s
    high = np.maximum(levels.max(axis=2), 0)
    low = np.maximum(-levels.min(axis=2), 0)
    plus = np.maximum(high / 31, low / 32)
    minus = np.maximum(high / 32, low / 31)
    multiplier = np.where(plus <= minus, plus, -minus).astype("<f2")
    multiplier[whole] = d[:, :, 0][whole]
    new_d = multiplier.astype("f")[:, :, None]
    coeff = np.divide(levels, new_d, out=np.zeros_like(levels), where=new_d != 0)
    quant = np.rint(coeff).clip(-32, 31).astype("i1")
    quant[whole] = s[whole]
    if (
        not np.isfinite(multiplier).all()
        or (abs(levels - new_d * quant) > 0.52 * abs(new_d) + 1e-6).any()
    ):
        raise ValueError("Group rounding exceeds half a step")
    return codes[:, pick], quant.reshape(rows, -1), multiplier


def columns(pick):
    import numpy as np

    return (np.array(pick)[:, None] * UNIT + np.arange(UNIT)).ravel()


def selection(mat, keep):
    """Track the residual sum for all choices, then search all one-for-one swaps."""
    import numpy as np

    n = len(mat)
    if (
        not 0 < keep < n
        or mat.shape != (n, n)
        or not np.allclose(mat, mat.T)
        or not np.isfinite(mat).all()
    ):
        raise ValueError("Invalid Gram matrix")
    diag = mat.diagonal()
    drops = np.zeros(n, dtype=bool)
    total = np.zeros(n)
    for _ in range(n - keep):
        k = int(np.argmin(np.where(drops, np.inf, 2 * total + diag)))
        total += mat[k]
        drops[k] = True
    for swaps in range(1001):
        old, new = np.flatnonzero(drops), np.flatnonzero(~drops)
        gain = (
            (diag[old] - 2 * total[old])[:, None]
            + (diag[new] + 2 * total[new])[None, :]
            - 2 * mat[np.ix_(old, new)]
        )
        i, j = np.unravel_index(gain.argmin(), gain.shape)
        if gain[i, j] >= -1e-12:
            return new.tolist(), swaps
        left, right = old[i], new[j]
        drops[left], drops[right] = False, True
        total += mat[right] - mat[left]
    raise ValueError("Swap search did not converge")


def masks(gram, k, keep=KEEP):
    import numpy as np

    ranked = np.argsort(-np.diag(gram), kind="stable").tolist()
    joint, swaps = selection(gram, keep)
    ordered = sorted(joint, key=lambda i: (-gram[i, i], i))
    shuffled = np.random.default_rng(SEED + 1024 + k).permutation(joint).tolist()
    return {
        DIAGONAL: ranked[:keep],
        SOURCE: joint,
        SORTED: ordered,
        SHUFFLE: shuffled,
    }, swaps
