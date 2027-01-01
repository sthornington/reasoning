"""Minimize a down-adapter response on histories while keeping specified inputs fixed."""

from pathlib import Path

import dense_scale_context_inputs as src

SCRIPT = Path(__file__)


def rows(lengths, start, end, block=2048):
    """Stream rows in float64, with equal mass per history and per token within it."""
    import numpy as np

    width = src.h.width(src.SOURCE)
    if not 0 <= start < end <= len(lengths) or block < 1:
        raise ValueError("Invalid history range")
    offsets = src.offsets(lengths, width)
    buf = np.empty((block, width), dtype=np.float64)
    used = 0
    with src.READY.with_suffix(".bin").open("rb") as stream:
        for i in range(start, end):
            n = lengths[i]
            stream.seek(offsets[i])
            positions = np.fromfile(stream, dtype="<f4", count=n * width).reshape(
                n, width
            )
            if not np.isfinite(positions).all():
                raise ValueError("Nonfinite inputs")
            step = (n * (end - start)) ** -0.5
            lo = 0
            while lo < n:
                num = min(n - lo, block - used)
                buf[used : used + num] = positions[lo : lo + num]
                buf[used : used + num] *= step
                used += num
                lo += num
                if used == block:
                    yield buf
                    used = 0
        if used:
            yield buf[:used]


def second_moment(batches, width):
    import numpy as np
    from scipy.linalg.blas import dsyrk

    gram = np.zeros((width, width), order="F")
    for block in batches:
        if block.ndim != 2 or block.shape[1] != width or not np.isfinite(block).all():
            raise ValueError("Wrong history width")
        gram = dsyrk(1.0, block.T, beta=1.0, c=gram, trans=0, lower=1, overwrite_c=1)
    if not 0 < np.trace(gram) < np.inf:
        raise ValueError("No feature energy")
    # Fill the untouched triangle without allocating index arrays of quadratic size.
    for i in range(width - 1):
        gram[i, i + 1 :] = gram[i + 1 :, i]
    return gram


def span(protected):
    import numpy as np
    from scipy.linalg import svd

    if protected.ndim != 2 or not len(protected) or not np.isfinite(protected).all():
        raise ValueError("Bad protected features")
    ids = {}
    for i, row in enumerate(protected):
        ids.setdefault(row.tobytes(), i)
    unique = protected[list(ids.values())].astype(float)
    norms = np.linalg.norm(unique, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("Empty protected row")
    q, sigma, _ = svd((unique / norms).T, full_matrices=False, lapack_driver="gesvd")
    u = q[:, sigma > sigma[0] * 1e-12].copy(order="F")
    if (
        u.shape[1] >= protected.shape[1]
        or np.max(np.abs(protected - (protected @ u) @ u.T)) > 1e-8
    ):
        raise ValueError("No free directions or incomplete span")
    return u, len(ids)


def cost(gram, left, right):
    import numpy as np

    return float(np.sum((gram @ left) * (left @ (right @ right.T))))


def solve(gram, u, left, right):
    """Solve P C (L + D) G + penalty D = 0 in range(P), G = R R transpose."""
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    width, rank = left.shape
    if (
        right.shape[0] != rank
        or gram.shape != (width, width)
        or u.shape[0] != width
        or not np.isfinite(gram).all()
        or not np.allclose(gram, gram.T, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("Incompatible response fit")
    lam = float(np.trace(gram)) / width
    base = cost(gram, left, right)
    if not 0 < lam < np.inf or not 0 < base < np.inf:
        raise ValueError("No original signal")
    eye = np.eye(rank)
    g = right @ right.T
    precondition = eye - np.linalg.solve(g, eye)
    if np.linalg.norm(precondition, ord=2) > 0.1:
        raise ValueError("Expected nearly orthonormal stored output directions")

    def null(x):
        return x - u @ (u.T @ x)

    rhs = -null(gram @ left)
    kernel = null(gram).T
    kernel = null(kernel)
    kernel.flat[:: width + 1] += lam
    factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
    delta = np.zeros_like(left)
    norm = np.linalg.norm(rhs @ g)
    if not norm > 0:
        raise ValueError("No available adjustment")
    for it in range(1, 17):
        delta = null(
            cho_solve(factor, rhs + lam * (delta @ precondition), check_finite=False)
        )
        error = null(gram @ (left + delta)) @ g + lam * delta
        rel = float(np.linalg.norm(error) / norm)
        if rel < 1.0e-9:
            break
    solution = left + delta
    ratio = cost(gram, solution, right) / base
    objective = ratio + lam * float(np.sum(delta**2)) / base
    if (
        not 0 <= rel < 1.0e-9
        or not 0 <= ratio <= objective <= 1 + 1.0e-9
        or np.max(np.abs(u.T @ delta)) > 1.0e-9
    ):
        raise ValueError("Failed constrained optimum checks")
    return solution, [lam, it, rel, ratio, objective]


def projected_energy(batches, updates, right):
    """Measure stored updates directly on held rows without materializing a Gram matrix."""
    import numpy as np

    keys = list(updates)
    rank = right.shape[0]
    maps = np.column_stack([updates[k] for k in keys])
    if maps.shape[1] != len(keys) * rank:
        raise ValueError("Unequal ranks")
    total = np.zeros(len(keys))
    g = right @ right.T
    for block in batches:
        z = (block @ maps).reshape(len(block), len(keys), rank)
        total += np.sum(z * (z @ g), axis=(0, 2))
    if not np.all(np.isfinite(total)) or np.any(total < 0):
        raise ValueError("Invalid activity")
    return dict(zip(keys, total.tolist(), strict=True))
