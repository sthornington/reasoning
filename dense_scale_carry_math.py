"""Build a first-order estimate from grouped writes and solve fixed-width swaps."""

from pathlib import Path

SCRIPT = Path(__file__)


def derivative(state, gain, eps):
    import numpy as np

    if state.ndim != 2 or gain.shape != (state.shape[-1],) or not eps > 0:
        raise ValueError("Invalid normalization")
    denom = np.sum(state * state, axis=1, keepdims=True) + eps * state.shape[1]
    scale = gain * np.sqrt(state.shape[1] / denom)
    return scale, state / denom


def project(writes, state, scale, dual):
    import numpy as np

    if (
        writes.shape[1:] != state.shape
        or dual.shape != state.shape
        or scale.shape != state.shape
    ):
        raise ValueError("Invalid derivative shape")
    radial = np.einsum("gnw,nw->gn", writes, dual)
    return (writes - radial[..., None] * state) * scale


def gram(values, ref):
    import numpy as np
    from scipy.linalg.blas import ssyrk

    size = values.shape[0]
    x = np.ascontiguousarray(values.reshape(size, -1), dtype="f")
    denom = float(np.sum(ref * ref, dtype=float))
    if not 0 < denom < np.inf or ref.size != x.shape[1]:
        raise ValueError("Degenerate reference")
    lower = ssyrk(1.0, x.T, trans=1, lower=1).astype(float) / denom
    g = lower + np.tril(lower, -1).T
    if not np.isfinite(g).all():
        raise ValueError("Nonfinite score")
    return g


def views(assignments, reference):
    # Input order is domain, position, group, prompt, hidden.
    import numpy as np

    if (
        reference.shape[:2] != (2, 6)
        or assignments.shape[:2] != (2, 6)
        or assignments.shape[3:] != reference.shape[2:]
    ):
        raise ValueError("Unmatched references")
    for domain in range(2):
        for step in range(6):
            x = assignments[domain, step]
            y = reference[domain, step]
            yield domain, step, False, x, y
            if step >= 2:
                yield domain, step, True, x[:, 1::2] - x[:, ::2], y[1::2] - y[::2]
            elif not np.array_equal(x[:, ::2], x[:, 1::2]) or not np.array_equal(
                y[::2], y[1::2]
            ):
                raise ValueError("Prefix changed before premise")


def objectives(assignments, reference, layers):
    import numpy as np

    n = assignments.shape[2]
    if n % layers or layers < 2:
        raise ValueError("Missing layer")
    all_steps = np.zeros((n, n))
    final = np.zeros_like(all_steps)
    for _, step, delta, x, y in views(assignments, reference):
        cell = gram(x, y)
        all_steps += cell / (16 if delta else 24)
        if step == 5:
            final += cell / 4
    owners = np.repeat(np.arange(layers), n // layers)
    sign = np.random.default_rng(7221).permutation(np.arange(layers)) % 2 * 2 - 1
    signed = sign[owners]
    return {
        "carry": all_steps,
        "block": all_steps * (owners[:, None] == owners),
        "signs": all_steps * np.outer(signed, signed),
        "last": final,
    }


def score(matrix, mask):
    import numpy as np

    v = np.asarray(mask, dtype=float).ravel()
    return float(v @ matrix @ v)


def best(matrix, mask):
    import numpy as np

    layers, groups = mask.shape
    v = mask.ravel().astype(float)
    row = (matrix @ v).reshape(mask.shape)
    diag = matrix.diagonal().reshape(mask.shape)
    ids = np.arange(layers)
    within = matrix.reshape(layers, groups, layers, groups)[ids, :, ids, :]
    # Exchange one removed group i with a retained group j in this layer.
    changes = (diag - 2 * row)[:, :, None] + (diag + 2 * row)[:, None, :] - 2 * within
    changes[~(mask[:, :, None] & ~mask[:, None, :])] = np.inf
    k, i, j = map(int, np.unravel_index(np.argmin(changes), changes.shape))
    return float(changes[k, i, j]), k, i, j


def optimize(matrix, start):
    import numpy as np

    n = start.size
    if (
        matrix.shape != (n, n)
        or start.dtype != bool
        or start.ndim != 2
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, matrix.T)
        or not start.any(1).all()
        or not (~start).any(1).all()
    ):
        raise ValueError("Unusable group costs or allocation")
    v = start.copy()
    value = initial = score(matrix, v)
    tol = 1.0e-11 * max(value, 1.0e-12)
    for steps in range(4 * n + 1):
        delta, k, i, j = best(matrix, v)
        if delta >= -tol:
            if (
                value < 0
                or value > initial
                or not np.array_equal(v.sum(axis=1), start.sum(axis=1))
            ):
                raise ValueError("Score or budget changed")
            return v, [initial, value, steps, delta]
        v[k, i], v[k, j] = False, True
        saved = score(matrix, v)
        if (
            not np.isclose(saved, value + delta, rtol=1e-10, atol=1e-12)
            or saved >= value
        ):
            raise ValueError("Inconsistent exchange")
        value = saved
    raise ValueError("Swap descent did not converge")


def measure(assignments, reference, masks):
    import numpy as np

    names = list(masks)
    vectors = np.stack([masks[m].ravel() for m in names]).astype("f")
    outputs = {k: [] for k in names}
    for _, _, _, x, y in views(assignments, reference):
        denom = np.sum(y * y, dtype=float)
        effects = vectors @ x.reshape(len(x), -1)
        for m, v in zip(names, effects, strict=True):
            outputs[m].append(float(np.sum(v * v, dtype=float) / denom))
    return outputs


def profile(cells):
    if len(cells) != 20:
        raise ValueError("Missing measurements")
    out = []
    for i in (0, 10):
        out.extend(
            [
                sum(cells[i + j] for j in (0, 1, 2, 4, 6, 8)) / 6,
                sum(cells[i + j] for j in (3, 5, 7, 9)) / 4,
            ]
        )
    return out
