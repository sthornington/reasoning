"""Translate BF16 updates to the existing Q6_K grid using training activations."""

import ctypes

BLOCK = 256
SIZE = 210
RIDGE = 0.025
SEED = 257103


def requantize(w, lib):
    """Reproduce llama.cpp's default Q6_K packing of a single matrix."""
    import numpy as np

    if (
        w.ndim != 2
        or w.shape[1] % BLOCK
        or w.dtype != np.float32
        or not w.flags.c_contiguous
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected finite contiguous rows")
    op = ctypes.CDLL(str(lib)).ggml_quantize_chunk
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
    out = np.empty((w.shape[0], w.shape[1] // BLOCK, SIZE), dtype=np.uint8)
    if (
        op(14, w.ctypes.data, out.ctypes.data, 0, len(w), w.shape[1], None)
        != out.nbytes
    ):
        raise ValueError("Invalid Q6_K packing")
    return out


def extract(data):
    """Return signed codes and signed scales, 16 coefficients to a scale."""
    import numpy as np

    if data.ndim != 3 or data.shape[2] != SIZE or data.dtype != np.uint8:
        raise ValueError("Invalid Q6_K payload")
    b = data.reshape(-1, SIZE)
    low = b[:, :128].reshape(-1, 2, 64)
    high = b[:, 128:192].reshape(-1, 2, 32)
    nibbles = np.stack((low & 15, low >> 4), axis=2).reshape(-1, 2, 4, 32)
    heads = np.stack([(high >> i) & 3 for i in range(0, 8, 2)], axis=2)
    codes = (nibbles | (heads << 4)).astype(np.int8) - 32
    scales = b[:, 192:208].view(np.int8).astype(np.float32) * b[:, 208:210].view(
        "<f2"
    ).astype(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError("Invalid step")
    return codes.reshape(len(data), -1), scales.reshape(len(data), -1)


def replace(data, codes):
    import numpy as np

    if (
        codes.shape != (data.shape[0], data.shape[1] * BLOCK)
        or codes.dtype != np.int8
        or codes.min() < -32
        or codes.max() > 31
    ):
        raise ValueError("Invalid Q6_K codes")
    packed = data.copy()
    target = packed.reshape(-1, SIZE)
    values = (codes + 32).astype(np.uint8).reshape(-1, 2, 4, 32)
    low = (values & 15).reshape(-1, 2, 2, 64)
    target[:, :128] = (low[:, :, 0] | (low[:, :, 1] << 4)).reshape(-1, 128)
    high = values >> 4
    target[:, 128:192] = sum(high[:, :, j] << (2 * j) for j in range(4)).reshape(-1, 64)
    return packed


def snap(ideal, step, current):
    """Nearest representable displacement, including saturated and zero-scale codes."""
    import numpy as np

    delta = np.divide(ideal, step, out=np.zeros_like(ideal), where=step != 0)
    return np.clip(current + np.rint(delta), -32, 31).astype(np.int8)


def refine(x, delta, step, current, *, control=False):
    """Coordinate descent on the training projection error with diagonal damping."""
    import numpy as np

    if (
        delta.shape != step.shape
        or delta.shape != current.shape
        or x.ndim != 2
        or delta.ndim != 2
        or x.shape[1] != delta.shape[1]
        or current.dtype != np.int8
        or not all(np.isfinite(v).all() for v in (x, delta, step))
    ):
        raise ValueError("Inconsistent activation or coefficient data")
    gram = x.T @ x / len(x)
    if control:
        signs = np.random.default_rng(SEED).choice([-1, 1], len(gram))
        gram *= np.outer(signs, signs)
    order = np.argsort(-gram.diagonal(), kind="stable")
    diag = np.diag_indices_from(gram)
    gram[diag] += RIDGE * np.maximum(gram[diag], 1e-12)
    result = snap(delta, step, current)
    # Store each input's output row contiguously. The diagonal is excluded below.
    err = np.ascontiguousarray(((result - current) * step - delta).T)
    start = float(((gram @ err) * err).sum(dtype=np.float64))
    for sweep in (order, order[::-1]):
        for j in sweep:
            target = delta[:, j] + err[j] - (gram[j] @ err) / gram[j, j]
            result[:, j] = snap(target, step[:, j], current[:, j])
            err[j] = (result[:, j] - current[:, j]) * step[:, j] - delta[:, j]
    end = float(((gram @ err) * err).sum(dtype=np.float64))
    if not 0 <= end <= start * 1.0001 + 1e-10:
        raise ValueError("Training error increased")
    return result
