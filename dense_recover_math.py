"""Estimate the part of a candidate channel deletion predictable by retained features."""

import math

import dense_codes as e

BLOCK = 256
GROUPS = 33
HIDDEN = 3072
DROP = 10
ANCHORS = 8
RANK = 28
WIDTH = (GROUPS - DROP) * BLOCK
FULL = GROUPS * BLOCK
PACKED = 110


def choose(gram, protected, remove=DROP):
    """Minimize joint squared error, requiring deletion of the padded group."""
    import numpy as np

    n = len(gram)
    if (
        gram.shape != (n, n)
        or not np.isfinite(gram).all()
        or not np.allclose(gram, gram.T)
        or not set(protected) <= set(range(n - 1))
        or not 1 <= remove <= n - len(set(protected))
    ):
        raise ValueError("Bad constrained deletion")
    allowed = set(range(n - 1)) - set(protected)
    gone = {n - 1}

    def cost(indices):
        x = sorted(indices)
        return float(gram[np.ix_(x, x)].sum())

    while len(gone) < remove:
        gone.add(min((cost(gone | {j}), j) for j in allowed - gone)[1])
    while True:
        v, i, j = min(
            (
                (cost(gone - {i} | {j}), i, j)
                for i in gone & allowed
                for j in allowed - gone
            ),
            default=(math.inf, 0, 0),
        )
        if v >= cost(gone) - 1e-12:
            return sorted(gone)
        gone = gone - {i} | {j}


def metric(output):
    """Return a linear map with identical calibration views and group normalization."""
    import numpy as np

    views = e.views(output.astype("d"))
    scales = [np.linalg.norm(v) for v in views]
    if not all(math.isfinite(x) and x > 0 for x in scales):
        raise ValueError("Degenerate output")
    basis = e.views(np.eye(len(output)))
    return np.vstack([u / s for u, s in zip(basis, scales, strict=True)]) / math.sqrt(
        len(views)
    )


def losses(ref, error):
    """Mean normalized squared errors for the four levels and their paired changes."""
    import numpy as np

    def power(z):
        return np.sum(z * z, dtype="d")

    if ref.shape != error.shape or not np.isfinite(error).all():
        raise ValueError("Mismatched error")
    vals = [
        float(power(a) / power(b))
        for a, b in zip(e.views(error), e.views(ref), strict=True)
    ]
    if not all(math.isfinite(x) and x >= 0 for x in vals):
        raise ValueError("Invalid metric")
    return [sum(vals[:4]) / 4, sum(vals[4:]) / 4]


def pca(features, weights, rank=RANK):
    """Smallest feature-space lift of the leading left singular vectors."""
    import numpy as np

    x = weights @ features
    vals, left = np.linalg.eigh(x @ x.T)
    if (
        not 1 <= rank <= len(vals)
        or not 0 < vals[-rank]
        or vals[-rank] < 1e-11 * vals[-1]
    ):
        raise ValueError("Insufficient rank")
    u = left[:, -rank:]
    a = (x.T @ u) / vals[-rank:]
    if not np.allclose(x @ a, u, rtol=1e-6, atol=1e-8):
        raise ValueError("Subspace replay failed")
    return a, u


def kernel(y, metric, axis=None):
    """Channel-group Gram matrix, optionally after optimal rank-limited repair."""
    import numpy as np
    import torch

    w = torch.as_tensor(metric, dtype=y.dtype, device=y.device)
    if axis is not None:
        u = torch.as_tensor(axis, dtype=y.dtype, device=y.device)
        w = w - u @ (u.T @ w)
    # Avoid materializing a 33 by 960 by 3072 tensor.
    gram = np.zeros((len(y), len(y)), dtype="d")
    for start in range(0, len(w), 128):
        v = (w[start : start + 128] @ y).flatten(1)
        gram += (v @ v.T).double().cpu().numpy()
    return (gram + gram.T) / 2


def features(gg, tables, source, inputs, layer, device):
    import numpy as np
    import torch

    down = tables[f"blk.{layer}.ffn_down.weight"]
    if down.tensor_type.name != "Q3_K":
        raise ValueError("Unsupported codes")
    w = torch.tensor(
        gg.dequantize(down.data, down.tensor_type).squeeze(),
        device=device,
        dtype=torch.float32,
    )
    hidden = torch.tensor(inputs, device=device, dtype=torch.float32)
    l, r = names(layer)
    if l in source:
        w = w + 2 * (
            torch.tensor(source[r].astype("f"), device=device)
            @ torch.tensor(source[l].astype("f"), device=device)
        )
    if (
        hidden.shape != (768, FULL)
        or w.shape != (HIDDEN, FULL)
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("Wrong activation shape")
    z = hidden.reshape(len(hidden), GROUPS, BLOCK).transpose(0, 1)
    grouped = w.reshape(HIDDEN, GROUPS, BLOCK).permute(1, 2, 0)
    return hidden, torch.bmm(z, grouped)


def names(i):
    return [f"blk.{i}.ffn_down.weight.lora_{p}" for p in ("a", "b")]


def columns(groups):
    import numpy as np

    return np.array([i * BLOCK + j for i in groups for j in range(BLOCK)])


def factors(layer, source, kept, extra=None):
    import numpy as np

    left, right = names(layer)
    rank = RANK + 4
    a = np.zeros((rank, WIDTH), dtype="<f2")
    b = np.zeros((HIDDEN, rank), dtype="<f2")
    if left in source:
        a[:4] = source[left][:, kept]
        b[:, :4] = source[right] * 8
        if not np.array_equal(b[:, :4] / 8, source[right]):
            raise ValueError("Failed tool factor scaling")
    if extra is not None:
        u, v = extra
        # Balance each factor pair before rounding. The serialized scale is 8/32.
        scale = np.sqrt(np.linalg.norm(v, axis=1) / np.linalg.norm(u, axis=0))
        a[4:] = (u * scale * 2).T
        b[:, 4:] = (v / scale[:, None] * 2).T
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite row")
    return {left: a, right: b}


def design(hidden, y, actual, source, layer):
    import numpy as np
    import torch

    raw = y.sum(0).cpu().numpy()
    agreement = losses(actual[512:], actual[512:] - raw[512:])
    w = metric(raw[:512])
    gram = kernel(y[:, :512], w)
    if not math.isclose(float(gram.sum()), 1, abs_tol=1e-4):
        raise ValueError("Mismatch between measured groups and full output")
    anchor = sorted(np.argsort(-gram.diagonal()[:-1], kind="stable")[:ANCHORS].tolist())
    anchors = columns(anchor)
    x = hidden.cpu().numpy()
    lift, axis = pca(x[:512, anchors].astype("d"), w)
    remaining = kernel(y[:, :512], w, axis)
    if np.linalg.eigvalsh(gram - remaining)[0] < -1e-5:
        raise ValueError("Inconsistent projected energy")
    records = {}
    changes = {}
    for kind, g in (("local", gram), ("conditional", remaining)):
        removed = choose(g, anchor)
        kept = columns([i for i in range(GROUPS) if i not in removed])
        target = (
            torch.index_select(y, 0, torch.tensor(removed, device=y.device))
            .sum(0)
            .cpu()
            .numpy()
        )
        a = np.zeros((WIDTH, RANK), dtype="d")
        a[np.searchsorted(kept, anchors)] = lift
        b = (axis.T @ w) @ target[:512]
        train = [float(x[np.ix_(removed, removed)].sum()) for x in (gram, remaining)]
        expected = w @ target[:512]
        if not np.allclose(
            [np.sum(expected**2), np.sum((expected - axis @ b) ** 2)],
            train,
            atol=2e-6,
            rtol=1e-4,
        ):
            raise ValueError("Prediction mismatch")
        for repair in (False, True):
            k = kind + ("-fit" if repair else "")
            mat = factors(layer, source, kept, (a, b) if repair else None)
            l, r = names(layer)
            pred = (
                (x[:, kept] @ mat[l][4:].astype("f").T)
                @ mat[r][:, 4:].astype("f").T
                * 0.25
            )
            residual = target - pred
            fit = losses(raw[:512], residual[:512])
            if not math.isclose(
                sum(fit) / 2, train[int(repair)], rel_tol=0.01, abs_tol=1e-5
            ):
                raise ValueError("Rounded prediction mismatch")
            records[k] = {
                "drop": removed,
                "train": fit,
                "check": losses(raw[512:], residual[512:]),
            }
            changes[k] = mat
    return {"anchors": anchor, "replay": agreement, "scores": records}, changes
