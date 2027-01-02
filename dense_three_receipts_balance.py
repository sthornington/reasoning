"""Cancel position contrasts in the compact attention weights, optionally preserving question effects."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_panels as panels
import dense_three_receipts_position as pos
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
s, f, k, n = pos.s, pos.s.f, pos.s.k, pos.n
base = panels.source(panels.TRAIN)
ROOT = panels.ROOT / "edit"
DONE = ROOT / "verified.json"
START, SPAN, KEEP, SHAM, CUT = ARMS = (
    "first",
    "span",
    "protect",
    "shuffled",
    "sensitive",
)
SIZE, COUNT = f.SIZE, f.COUNT
SEED = 701334


def head(a):
    if a not in ARMS:
        raise ValueError("Unknown contrast edit")
    return ROOT / (a + ".attention")


def config():
    return {
        "script": checksum(SCRIPT),
        "projection": checksum(f.head(f.LATE)),
        "calibration": read(base.DONE)["digest"],
        "panels": checksum(panels.SCRIPT),
        "position": checksum(pos.SCRIPT),
        "seed": SEED,
    }


def keys(m, ids):
    """Locate both source spans only for measuring calibration contrasts."""
    import numpy as np

    reader = isolated(pos)
    reader.p = m
    sites = np.array(reader.sites(ids))
    ordered = np.sort(sites, axis=1)
    if (ordered[:, 1] - ordered[:, 0] < 3).any():
        raise ValueError("Overlapping sources")
    raw = np.memmap(m.DONE.with_suffix(".bin"), mode="r", dtype="u1")
    data = np.ndarray(
        (len(ids), k.MAXLEN, n.D),
        dtype="<f2",
        buffer=raw,
        strides=(m.STRIDE, 2 * n.D, 2),
    )
    states = data[
        np.arange(len(ids))[:, None, None], ordered[:, :, None] + np.arange(3)
    ].astype(np.float64)
    length = np.linalg.norm(states, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length == 0).any():
        raise ValueError("Bad calibration states")
    states *= math.sqrt(n.D) / length
    return states, sites


def contrasts(states, m):
    import numpy as np

    if states.shape != (len(m.TEST) * 2 * m.SIZE, 2, 3, n.D):
        raise ValueError("Unmatched contrast geometry")
    d = (states[:, 0] - states[:, 1]).reshape(len(m.TEST), m.SIZE, 2, 3, n.D)
    # Average over the two questions about the same list before taking a mean
    # across lists. The target designation never enters this position effect.
    shared = d.mean(axis=2)
    signal = (d[:, :, 0] - d[:, :, 1]) / 2
    if np.max(np.abs(signal[::2])) > 1e-7:
        raise ValueError("Question reached a causally earlier position")
    return shared, signal[1::2]


def correction(w, remove, protect=None):
    """Minimum Frobenius update sending remove to zero, unchanged on protect."""
    import numpy as np

    if w.ndim != 2 or remove.ndim != 2 or w.shape[1] != remove.shape[1]:
        raise ValueError("Incompatible update")
    free = remove.copy()
    if protect is not None:
        _, sv, vt = np.linalg.svd(protect, full_matrices=False)
        basis = vt[sv > max(1e-10, sv[0] * 1e-9)]
        free -= (free @ basis.T) @ basis
    if np.linalg.matrix_rank(free, tol=1e-8) != len(remove):
        raise ValueError("Unidentifiable contrast")
    edit = -(w @ remove.T) @ np.linalg.pinv(free.T, rcond=1e-10)
    if np.max(np.abs((w + edit) @ remove.T)) > 1e-7 or (
        protect is not None and np.max(np.abs(edit @ protect.T)) > 1e-7
    ):
        raise ValueError("Failed contrast constraints")
    return edit


def variants(w, shared, signal):
    import numpy as np

    mean = shared.mean(1)
    full = mean.reshape(-1, n.D)
    sensitive = signal.reshape(-1, n.D)
    first = correction(w, mean[:, 0])
    all_three = correction(w, full)
    protected = correction(w, full, sensitive)
    # Randomly exchange the listing positions per family, with equal signs.
    rng = np.random.default_rng(SEED)
    signs = rng.permutation(np.tile([-1.0, 1.0], base.SIZE // 2))
    sham = correction(w, (shared * signs[None, :, None, None]).mean(1).reshape(-1, n.D))
    sham *= np.linalg.norm(protected) / np.linalg.norm(sham)
    # Complementary lesion drops only what changes across requests.
    lesion = correction(w, sensitive)
    return dict(zip(ARMS, (first, all_three, protected, sham, lesion), strict=True))


def compute():
    import numpy as np

    ids = base.checked()
    shared, signal = contrasts(keys(base, ids)[0], base)
    path = f.head(f.LATE)
    src = path.read_bytes()
    if f.HEADER.unpack_from(src) != f.flags(f.LATE):
        raise ValueError("Wrong base header")
    packed = np.frombuffer(
        src, dtype="<f4", offset=f.HEADER.size, count=f.RANK * (n.D + 1)
    ).reshape(f.RANK, n.D + 1)
    w = packed[:, :-1].astype(float)
    data, metrics = {}, {}
    for a, delta in variants(w, shared, signal).items():
        layer = packed.copy()
        layer[:, :-1] = w + delta
        new = layer[:, :-1].astype(float)
        change = new - w
        if not np.isfinite(new).all():
            raise ValueError("Nonfinite edit")

        def rms(x):
            return float(np.sqrt(np.mean(x * x)))

        nuisance = shared.mean(1)
        metrics[a] = [
            float(np.linalg.norm(change)),
            rms(nuisance[:, 0] @ new.T),
            rms(nuisance @ new.T),
            rms(signal @ change.T),
            rms(signal @ new.T),
        ]
        if a == KEEP and max(metrics[a][1:4]) > 1e-5:
            raise ValueError("Export lost constraints")
        data[a] = (
            src[: f.HEADER.size] + layer.tobytes() + src[f.HEADER.size + layer.nbytes :]
        )
    metrics[f.LATE] = [
        0.0,
        rms(nuisance[:, 0] @ w.T),
        rms(nuisance @ w.T),
        0.0,
        rms(signal @ w.T),
    ]
    return data, metrics


@cache
def checked(file=DONE):
    base.checked()
    f.checked()
    doc = n.STORE.load(file, config())
    src = f.head(f.LATE).read_bytes()
    end = f.HEADER.size + 4 * f.RANK * (n.D + 1)
    unique = {src}
    for a in ARMS:
        raw = head(a).read_bytes()
        if (
            len(raw) != SIZE
            or checksum(head(a)) != doc["heads"][a]
            or raw[: f.HEADER.size] != src[: f.HEADER.size]
            or raw[end:] != src[end:]
        ):
            raise ValueError("Changed unrelated weights")
        for j in range(f.RANK):
            start = f.HEADER.size + 4 * (j * (n.D + 1) + n.D)
            if raw[start : start + 4] != src[start : start + 4]:
                raise ValueError("Changed key bias")
        unique.add(raw)
        if len(doc["metrics"][a]) != 5 or not all(
            math.isfinite(x) and x >= 0 for x in doc["metrics"][a]
        ):
            raise ValueError("Broken contrast metrics")
    if len(unique) != len(ARMS) + 1:
        raise ValueError("Duplicated edit")
    return doc


def run():
    if DONE.exists():
        return checked()
    base.checked()
    f.checked()
    cfg = config()
    raw, metrics = compute()
    if (raw, metrics) != compute():
        raise ValueError("Unstable edit")
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, b in raw.items():
        head(a).write_bytes(b)
    n.STORE.save(
        DONE,
        cfg,
        {"metrics": metrics, "heads": {a: checksum(head(a)) for a in ARMS}},
        checked,
    )
    print(
        "Verified calibration",
        [(a, [round(t, 5) for t in v]) for a, v in metrics.items()],
    )


def job():
    prev = f.job()
    return replace(
        prev,
        key="receipts-open-balance-fit",
        marker=DONE,
        command=(*prev.command[:-1], "--receipt-balance"),
        requires=(base.DONE, f.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
