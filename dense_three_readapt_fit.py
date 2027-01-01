"""Separate a stale five-row comparison from lost information after pruning."""

import math
import struct
import sys
from pathlib import Path

import dense_three_readapt_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
old = cap.selector
ORIGIN = cap.physical.fit.ORIGIN
ROOT = cap.ROOT / "fits"
W = old.W
STORE = cap.export.local.STORE
BASE, TEACHER, TRANSPORT, SWAP, RESET = ORDER = (
    "frozen",
    "teacher",
    "aligned",
    "exchanged",
    "restore",
)
EDITS = ORDER[1:-1]
ORIGINAL = old.head(ORIGIN, old.ONLY)
LENGTH = 5 * 4 * W


def marker(c):
    if c not in cap.CUTS:
        raise ValueError("Unregistered cut")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unknown comparison")
    return (
        ORIGINAL if a in (BASE, RESET) else marker(c).with_name(c + "-" + a + ".head")
    )


def config(c):
    return {
        "program": checksum(SCRIPT),
        "capture": checksum(cap.SCRIPT),
        "input": [read(cap.marker(c, p))["digest"] for p in cap.PANELS],
        "reference": read(old.marker(ORIGIN))["digest"],
        "old": checksum(ORIGINAL),
        "method": checksum(old.SCRIPT),
        "observations": read(cap.twin.long.DEST)["digest"],
        "model": read(cap.export.READY)["digest"],
        "ridge": old.RIDGE,
    }


def targets(keys, votes, source):
    """The exchanged control keeps evidence, wording, rule and alphabet fixed."""
    import numpy as np

    if source.shape != (4, len(keys), 5) or not np.isfinite(source).all():
        raise ValueError("Wrong source dimensions")
    _, _, swap, _ = old.maths.parent.tangent.layout(keys)
    return {
        TEACHER: np.broadcast_to(old.targets(keys, votes), source.shape),
        TRANSPORT: source,
        SWAP: source[:, swap],
    }


def solve(x, guard, labels):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    if (
        x.ndim != 3
        or x.shape[0] != 4
        or not x.shape[1]
        or any(labels[k].shape != (*x.shape[:2], 5) for k in EDITS)
    ):
        raise ValueError("Mismatched histories and targets")
    z = old.maths.solver.project(x.reshape(-1, x.shape[-1]), guard)
    g = z.T @ z
    g.flat[:: len(g) + 1] += old.RIDGE * g.trace() / len(z)
    solver = cho_factor(g, lower=True)
    result = {}
    for k in EDITS:
        rhs = labels[k].reshape(-1, 5)
        v = cho_solve(solver, z.T @ rhs).astype("<f4")
        if not np.isfinite(v).all() or np.max(np.abs(guard @ v)) >= 1.0e-4:
            raise ValueError("Unprotected command directions")
        result[k] = v
    return result


def load(c):
    import numpy as np

    old.checked(ORIGIN)
    (src, _, _, prior_guard, keys, votes, _), qs = old.prior.load(ORIGIN)
    frozen = (
        np.frombuffer(ORIGINAL.read_bytes()[-LENGTH:], dtype="<f4")
        .reshape(5, W)
        .T.copy()
    )
    labels = targets(keys, votes, src @ frozen)
    # Independently reproduce the old serialized fit, including float32 rounding.
    if not np.array_equal(solve(src, prior_guard, labels)[TEACHER], frozen):
        raise ValueError("540 MB comparison failed to reproduce")
    x = np.stack([cap.basis.states(cap.stage(c, p).checked())[0] for p in cap.VIEWS])
    raw = cap.stage(c, cap.GUARD).checked()
    guard = (
        np.fromfile(raw, dtype="<f4", count=96 * (W + 12))
        .reshape(96, -1)[:, :W]
        .astype(float)
    )
    if src.shape != x.shape or len(keys) != cap.twin.N or not np.isfinite(x).all():
        raise ValueError("Different training scenarios")
    return x, guard, keys, qs, labels, frozen


def diagnostics(x, guard, keys, qs, labels, frozen):
    """Keep all descriptions, goals and request codes of one scenario together."""
    import numpy as np

    results = {k: np.full(x.shape[:2], np.nan) for k in ORDER[:-1]}
    results[BASE] = old.product(x @ frozen)
    folds = np.array([k[1] % 4 for k in keys])
    if set(folds) != set(range(4)):
        raise ValueError("Missing fold")
    for i in range(4):
        test = folds == i
        ws = solve(x[:, ~test], guard, {k: v[:, ~test] for k, v in labels.items()})
        for k, v in ws.items():
            results[k][:, test] = old.product(x[:, test] @ v)
        print("Verified scenario fold", i, flush=True)
    src = old.basis.old.src
    counts = {}
    for a, preds in results.items():
        if not np.isfinite(preds).all():
            raise ValueError("Incomplete predictions")
        scores = []
        for col in preds:
            signs = src.gate.signs(qs, col)
            scores.append(
                src.scores.measure(
                    qs,
                    [[q.uid, s, 1, True, None] for q, s in zip(qs, signs, strict=True)],
                )[0]
            )
        counts[a] = [len(set.intersection(*(z[k] for z in scores))) for k in old.UNITS]
    return counts


def checked(c, file=None):
    doc = STORE.load(file or marker(c), config(c))
    if set(doc["heads"]) != set(EDITS) or set(doc["held"]) != set(ORDER[:-1]):
        raise ValueError("Incomplete reader family")
    original = ORIGINAL.read_bytes()
    if original[-LENGTH - 8 : -LENGTH] != struct.pack("<ii", 5, 0):
        raise ValueError("Wrong reference reader")
    hashes = {checksum(ORIGINAL)}
    for a, (sha, drift) in doc["heads"].items():
        file = head(c, a)
        v = file.read_bytes()
        if (
            len(v) != len(original)
            or v[:-LENGTH] != original[:-LENGTH]
            or sha != checksum(file)
            or sha in hashes
            or not 0 <= drift < 1.0e-4
            or not all(
                math.isfinite(t[0]) for t in struct.iter_unpack("<f", v[-LENGTH:])
            )
        ):
            raise ValueError("Different deployment or projection")
        hashes.add(sha)
    for r in doc["held"].values():
        if any(
            not isinstance(n, int) or not 0 <= n <= limit
            for n, limit in zip(r, (1536, 768, 768, 384, 128), strict=True)
        ):
            raise ValueError("Invalid diagnostic counts")
    return doc


def run(c):
    if marker(c).exists():
        return checked(c)
    import numpy as np

    initial = config(c)
    x, guard, keys, qs, labels, frozen = load(c)
    held = diagnostics(x, guard, keys, qs, labels, frozen)
    weights = solve(x, guard, labels)
    ROOT.mkdir(exist_ok=True, parents=True)
    heads = {}
    for a, w in weights.items():
        path = head(c, a)
        path.write_bytes(ORIGINAL.read_bytes()[:-LENGTH] + w.T.tobytes())
        heads[a] = [checksum(path), float(np.max(np.abs(guard @ w)))]
    if initial != config(c):
        raise ValueError("Inputs changed")
    STORE.save(
        marker(c), initial, {"heads": heads, "held": held}, lambda p: checked(c, p)
    )
    for a, r in held.items():
        print(c, a, *r, flush=True)


def job(c):
    from campaign import Work

    return Work(
        "readapt-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--readapt-fit", c),
        (cap.marker(c, cap.PANELS[-1]), old.marker(ORIGIN), cap.twin.long.DEST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
