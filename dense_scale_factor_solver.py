"""Train from the interactions alone while excluding the other three components."""

from pathlib import Path

import dense_scale_factor_features as h
import dense_scale_path_balance as split

p, a = h.p, h.p.a
SCRIPT = Path(__file__)
RANK = 12
COPY, GAIN = "copy", "gain"
TASKS = (COPY, GAIN)


def parts(x, idx):
    return a.components(x[idx]).transpose(1, 0, 2)


def protected_complement(rows, other):
    """Identical earlier tokens can produce many copies of the same direction."""
    import numpy as np

    unique = {}
    for i, v in enumerate(other):
        unique.setdefault(v.tobytes(), i)
    basis = other[list(unique.values())]
    try:
        projected = split.remove(rows, basis)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd

        u, values, _ = svd(basis.T, full_matrices=False, lapack_driver="gesvd")
        span = u[:, values > values[0] * 1e-12]
        projected = rows - (rows @ span) @ span.T
    if not np.isfinite(projected).all() or np.max(np.abs(projected @ other.T)) > 1e-8:
        raise ValueError("Unprotected direction after projection")
    return projected


def learn(hidden, guard, current, donor, idx, rank=RANK):
    import numpy as np

    if (
        hidden.ndim != 3
        or hidden.shape[1] != 4
        or guard.shape[1:] != hidden.shape[1:]
        or len(current) != len(hidden)
        or current.shape != donor.shape
        or sorted(idx.ravel()) != list(range(len(hidden)))
    ):
        raise ValueError("Unmatched hidden inputs")
    # The natural row order is irrelevant. Only the training groups enter the solve.
    x = parts(hidden[:, -1], idx)
    other = np.vstack(
        [
            x[:3].reshape(-1, x.shape[-1]),
            hidden[:, :3].reshape(-1, x.shape[-1]),
            guard.reshape(-1, x.shape[-1]),
        ]
    )
    norms = np.linalg.norm(other, axis=1, keepdims=True)
    if not np.all(norms > 0) or not np.isfinite(norms).all():
        raise ValueError("Invalid protected input")
    other /= norms
    projected = protected_complement(x[3], other)
    source = parts(current, idx)[3]
    target = parts(donor, idx)[3]
    result = {}
    for name, y in ((COPY, target - source), (GAIN, source)):
        read, write = split.relative(projected, y, rank)
        if np.max(np.abs(other @ read)) > 1e-6 or not np.isfinite(write).all():
            raise ValueError("Protected directions were fit")
        result[name] = read, write
    return result


def audit(x, idx, current, donor, weights, task):
    import numpy as np

    read, write = weights
    delta = (x @ read) @ write
    source = parts(current, idx)[3]
    goal = parts(donor, idx)[3] - source if task == COPY else source
    mean, left, right, pred = parts(delta[:, -1], idx)
    e = np.sum(goal**2)
    if e <= 0 or task not in TASKS:
        raise ValueError("Unknown or zero target")

    def energy(z):
        return float(np.sum(z**2) / e)

    return [
        energy(goal - pred),
        energy(pred),
        energy(mean),
        energy(left),
        energy(right),
        energy(delta[:, :3]) / 12,
    ]


def protected(hidden, guard, idx, weights):
    import numpy as np

    read, write = weights

    def rms(y):
        return np.sum(y**2) / len(y)

    x = parts(hidden[:, -1], idx)
    early = hidden[:, :3].reshape(-1, x.shape[-1])
    prompts = guard.reshape(-1, x.shape[-1])

    def energy(y):
        return rms((y @ read) @ write)

    base = energy(x[3])
    if not base > 0:
        raise ValueError("Missing trained interaction")
    return [float(energy(v) / base) for v in (*x[:3], early, prompts)]
