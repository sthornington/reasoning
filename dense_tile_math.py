"""Select and relocate Q3_K units of sixteen without changing neighboring codes."""

import dense_recover_math as f

TILE = 16
COUNT = f.WIDTH // TILE
LIVE = (f.FULL - 96) // TILE
PAIR, LEVEL, SHIFT = ARMS = ("pair", "level", "shift")


def changes(x, wrong):
    import numpy as np

    groups = np.split(x, 4)
    tools = groups[-1].reshape(-1, 8, x.shape[1])

    def compare(left, right):
        return left - (np.roll(right, 1, axis=0) if wrong else right)

    return [
        *(compare(a[::2], a[1::2]) for a in groups[:3]),
        compare(tools[:, [0, 0, 3, 7]], tools[:, [2, 4, 6, 5]]).reshape(-1, x.shape[1]),
    ]


def energy(views, norms):
    import numpy as np

    pieces = []
    for x in views:
        z = np.einsum("ij,ij->j", x, x, dtype="d") * norms
        if not np.isfinite(z).all() or z.min() < 0 or z.sum() <= 0:
            raise ValueError("Invalid calibration view")
        pieces.append(z / z.sum())
    return np.mean(pieces, axis=0).reshape(-1, TILE).sum(axis=1)


def select(scores, local, count=None):
    """Maximize the additive selection score at fixed size and exchange count."""
    import numpy as np

    if (
        scores.ndim != 1
        or not np.isfinite(scores).all()
        or len(local) == 0
        or sorted(set(local)) != list(local)
        or min(local) < 0
        or max(local) >= len(scores)
    ):
        raise ValueError("Unusable ranking")
    order = np.argsort(-scores, kind="stable")
    retained = np.isin(order, local)
    if count is None:
        count = int((~retained[: len(local)]).sum())
    if not 0 <= count <= min(len(local), len(order) - len(local)):
        raise ValueError("Invalid number of transfers")
    new = sorted(order[~retained][:count])
    losing = order[retained][len(local) - count :]
    result = np.array(local, dtype=np.int64)
    result[np.isin(local, losing)] = new
    if len(set(result)) != len(local) or np.count_nonzero(result != local) != count:
        raise ValueError("Selection did not replay")
    return result


def plans(x, norms, local):
    import numpy as np

    if (
        x.shape != (512, f.FULL)
        or norms.shape != (f.FULL,)
        or np.any(norms[LIVE * TILE :])
        or np.any(norms[: LIVE * TILE] <= 0)
        or len(local) != COUNT
    ):
        raise ValueError("Unexpected fit inputs or padding")
    clean = changes(x, False)
    if not all(
        np.array_equal(x, y) for x, y in zip(clean, f.e.views(x)[4:], strict=True)
    ):
        raise ValueError("Matched differences changed")
    scores = {
        PAIR: energy(clean, norms),
        LEVEL: energy(np.split(x, 4), norms),
        SHIFT: energy(changes(x, True), norms),
    }
    selected = select(scores[PAIR][:LIVE], local)
    count = int(np.count_nonzero(selected != local))
    layouts = {k: select(s[:LIVE], local, count) for k, s in scores.items()}
    if not np.array_equal(layouts[PAIR], selected):
        raise ValueError("Unmatched selections")
    return layouts


def columns(units):
    import numpy as np

    return (np.asarray(units)[:, None] * TILE + np.arange(TILE)).ravel()


def unpack(raw):
    """Return signed 3-bit values, signed 6-bit factors and FP16 block scales."""
    import numpy as np

    if raw.ndim != 3 or raw.shape[2] != 110 or raw.dtype != np.uint8:
        raise ValueError("Not a matrix of Q3_K blocks")
    blocks = raw.reshape(-1, 110)

    def extract(part, n, step):
        return (
            (
                part[:, None, :]
                >> np.arange(0, n * step, step, dtype="u1")[None, :, None]
            )
            & ((1 << step) - 1)
        ).reshape(len(blocks), -1)

    high = extract(blocks[:, :32], 8, 1)
    low = (
        (
            blocks[:, 32:96].reshape(-1, 2, 1, 32)
            >> np.arange(0, 8, 2, dtype="u1")[None, None, :, None]
        )
        & 3
    ).reshape(-1, 256)
    levels = (low | (high << 2)).astype("i1") - 4
    codes = (
        extract(blocks[:, 96:104], 2, 4) | (extract(blocks[:, 104:108], 4, 2) << 4)
    ).astype("i1") - 32
    steps = (
        np.ascontiguousarray(blocks[:, 108:])
        .view("<f2")
        .reshape(raw.shape[:2])
        .astype("f")
    )
    return levels.reshape(len(raw), -1, TILE), codes.reshape(len(raw), -1), steps


def pack(levels, codes, steps):
    import numpy as np

    if (
        levels.shape != (*codes.shape, TILE)
        or codes.shape != (len(steps), 16 * steps.shape[1])
        or levels.min() < -4
        or levels.max() > 3
        or codes.min() < -32
        or codes.max() > 31
        or not np.isfinite(steps).all()
    ):
        raise ValueError("Invalid Q3_K components")
    v = (levels + 4).astype("u1").reshape(-1, 256)
    sc = (codes + 32).astype("u1").reshape(-1, 16)
    out = np.empty((len(v), 110), dtype="u1")

    def join(bits, n, step):
        source = bits.reshape(len(bits), n, -1)
        return np.bitwise_or.reduce(
            source << np.arange(0, n * step, step, dtype="u1")[None, :, None], axis=1
        )

    out[:, :32] = join(v >> 2, 8, 1)
    out[:, 32:96] = join((v & 3).reshape(-1, 128), 4, 2).reshape(-1, 64)
    out[:, 96:104] = join(sc & 15, 2, 4)
    out[:, 104:108] = join(sc >> 4, 4, 2)
    out[:, 108:] = np.ascontiguousarray(steps, dtype="<f2").reshape(-1, 1).view("u1")
    return out.reshape(*steps.shape, 110)


def relocate(parts, local, selected):
    import numpy as np

    levels, codes, steps = parts
    base = np.asarray(local).reshape(-1, 16)
    if np.any(base != base[:, 0, None] + np.arange(16)) or np.any(base[:, 0] % 16):
        raise ValueError("Need intact destination blocks")
    host = steps[:, base[:, 0] // 16]
    move = np.flatnonzero(np.asarray(local) != selected)
    donor = selected[move]
    out = codes[:, local].copy()
    dest = host[:, move // 16]
    target = steps[:, donor // 16] * codes[:, donor]
    ratio = np.divide(target, dest, out=np.zeros_like(target), where=dest != 0)
    rounded = np.rint(ratio)
    clipped = np.clip(rounded, -32, 31)
    out[:, move] = clipped.astype("i1")
    saturated = int(np.sum(clipped != rounded) + np.sum((dest == 0) & (target != 0)))
    return pack(levels[:, selected], out, host), saturated
