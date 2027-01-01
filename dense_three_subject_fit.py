"""Estimate a compact locator for dates bound to the requested subject."""

import array
import math
import struct
import sys
from pathlib import Path

import dense_three_subject_capture as cap
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = cap.ROOT / "fit"
prior = cap.prior
d = prior.d
CUTS = prior.a.CUTS
STORE = prior.a.STORE
BASE, JOINT, READ, COPY, FREEZE, LAG, OTHER, SHIFT, RESET = ORDER = (
    "match",
    "joint",
    "read",
    "copy",
    "freeze",
    "lag",
    "other",
    "shift",
    "rollback",
)
EDITS = ORDER[1:-1]
MAPS = JOINT, LAG, OTHER
WINDOW = 16
N = WINDOW * cap.CHANNELS
RIDGE = 0.001
POLICY = prior.old.POLICY
START = POLICY + 12 + 8 * d.D
END = START + 4 * d.D


def marker(c):
    if c not in CUTS:
        raise ValueError("Unregistered size")
    return ROOT / (c + ".json")


def head(c, a):
    if a not in ORDER:
        raise ValueError("Unregistered condition")
    if a in (BASE, RESET):
        return prior.head(c, prior.EXACT)
    return ROOT / (c + "-" + a + ".head")


def config(c):
    prior.checked(c)
    return {
        "script": checksum(SCRIPT),
        "capture": checksum(cap.SCRIPT),
        "parent": read(prior.marker(c))["digest"],
        "training": read(cap.marker(c))["digest"],
        "before": checksum(head(c, BASE)),
        "ridge": RIDGE,
        "natives": [cap.runner.native(k).built() for k in cap.runner.KINDS],
    }


def targets():
    # Only the training split supplies labels to the optimizer. On equal dates
    # the mismatching counterpart disambiguates the requested card position.
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        str(d.panel.data.d.c.s.tokenizer_path() / "tokenizer.json")
    )
    histories = d.inputs()
    queries = d.panel.questions(d.panel.checked()["names"]) + 2 * d.panel.exam()
    if len(queries) != len(histories):
        raise ValueError("Unpaired history")

    def encoded(s):
        ids = tok.encode(s, add_special_tokens=False).ids
        if len(ids) != 7:
            raise ValueError("Expected a seven-token date")
        return ids

    def unique(x, seq):
        hits = [i for i in range(len(x)) if x[i : i + len(seq)] == seq]
        if len(hits) != 1:
            raise ValueError("Missing unique card on mismatching evidence")
        return hits[0]

    result = np.full((len(queries), 2), -1, dtype=int)
    for i in range(0, len(queries), 8):
        first = i + 4
        wanted = queries[first]["gold"]
        if not wanted.startswith("WEB "):
            raise ValueError("Wrong action order")
        ids = encoded(wanted[4:])
        foil = encoded("1997-11" if i < d.TRAIN else "1998-12")
        where = [unique(histories[first][2:], seq) for seq in (ids, foil)]
        if where[0] == where[1]:
            raise ValueError("Indistinguishable cards")
        for j in range(first, i + 8):
            seq = histories[j][2:]
            if any(
                seq[pos : pos + 7] != tok_ids
                for pos, tok_ids in zip(where, (ids, foil), strict=True)
            ):
                raise ValueError("Counterfactual moved the requested card")
            result[j] = where
    return result


def windows(x):
    import numpy as np

    if x.ndim != 3 or x.shape[-1] != 4 or not np.isfinite(x).all():
        raise ValueError("Invalid contact matrix")
    u = np.pad(x, ((0, 0), (WINDOW, 0), (0, 0)))
    w = np.lib.stride_tricks.sliding_window_view(u, WINDOW, axis=1)
    return np.ascontiguousarray(
        w[:, : x.shape[1], :, ::-1].transpose(0, 1, 3, 2), dtype=float
    ).reshape(len(x), x.shape[1], N)


def learn(x, lens, y):
    import numpy as np
    from scipy.optimize import minimize

    if (
        y.shape != (len(x), 2)
        or lens.shape != (len(x),)
        or (lens > x.shape[1]).any()
        or (y < 0).any()
        or (y >= lens[:, None]).any()
        or (y[:, 0] == y[:, 1]).any()
    ):
        raise ValueError("Invalid training positions")
    h = windows(x[:, : max(lens)])
    rows = np.arange(len(x))
    valid = np.arange(h.shape[1])[None, :] < lens[:, None]
    mat = h.reshape(-1, N)

    def solve(t):
        def loss(w):
            z = (mat @ w).reshape(valid.shape)
            z[~valid] = -np.inf
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            sums = p.sum(axis=1)
            err = (np.log(sums) - z[rows, t]).mean()
            p /= sums[:, None]
            p[rows, t] -= 1
            return err + 0.5 * RIDGE * (w @ w), mat.T @ p.ravel() / len(
                rows
            ) + RIDGE * w

        result = minimize(
            loss,
            np.zeros(N),
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 200},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError("Unstable position fit")
        return result.x.astype("<f4")

    lag = np.zeros((WINDOW, 4), dtype="<f4")
    lag[6, ::2] = lag[5, 1::2] = 0.25
    return {JOINT: solve(y[:, 0]), OTHER: solve(y[:, 1]), LAG: lag.ravel()}


def install(before, weights):
    if (
        len(before) != 935020
        or struct.unpack_from("<i", before, POLICY) != (10,)
        or set(weights) != set(MAPS)
        or any(
            len(w) != 4 * N or not all(map(math.isfinite, array.array("f", w)))
            for w in weights.values()
        )
    ):
        raise ValueError("Invalid input file or weights")

    def pack(code, which=JOINT):
        body = before[POLICY + 4 :]
        if code in (13, 16):
            body = before[POLICY + 4 : START] + before[END:]
        return (
            before[:POLICY]
            + struct.pack("<i", code)
            + body
            + (weights[which] if code != 17 else b"")
        )

    result = {a: pack(13, a) for a in MAPS}
    result.update({READ: pack(14), COPY: pack(15), SHIFT: pack(16), FREEZE: pack(17)})
    if set(result) != set(EDITS) or len(set(result.values())) != len(EDITS):
        raise ValueError("Unmatched controls")
    return result


def checked(c, file=None):
    doc = STORE.load(file or marker(c), config(c))
    raw = {a: head(c, a).read_bytes() for a in EDITS}
    maps = {a: raw[a][-4 * N :] for a in MAPS}
    if (
        raw != install(head(c, BASE).read_bytes(), maps)
        or doc["files"] != {a: checksum(head(c, a)) for a in EDITS}
        or set(doc["locations"]) != {BASE, *MAPS, SHIFT}
    ):
        raise ValueError("Changed location files")
    for orders in doc["locations"].values():
        for counts, n in zip(orders, (768, 192, 192), strict=True):
            prior.a.ensure_bounds(counts, [n, n, n // 2, n // 2])
            if counts[0] + counts[1] > n or sum(counts[2:]) != counts[0]:
                raise ValueError("Inconsistent location overlap")
    return doc


def locate(x, lens, w):
    import numpy as np

    positions = []
    for i in range(0, len(x), 64):
        a = lens[i : i + 64]
        mat = windows(x[i : i + 64, : max(a)])
        scores = mat @ w.astype(float)
        scores[np.arange(mat.shape[1])[None, :] >= a[:, None]] = -np.inf
        positions.extend(scores.argmax(axis=1))
    return np.array(positions)


def location_scores(pos, y):
    import numpy as np

    out = []
    for start, n in ((0, d.TRAIN), (d.TRAIN + d.HELD, d.HELD), (d.TRAIN, d.HELD)):
        group = np.arange(start, start + n)
        mask = group[(group & 4) > 0]
        right = pos[mask] == y[mask, 0]
        out.append(
            [
                int(right.sum()),
                int((pos[mask] == y[mask, 1]).sum()),
                int(right[(mask & 2) == 0].sum()),
                int(right[(mask & 2) != 0].sum()),
            ]
        )
    return out


def fit(c):
    import numpy as np

    if marker(c).exists():
        return checked(c)
    cfg = config(c)
    raw = np.fromfile(cap.checked(c), dtype="<f4", count=d.N * (cap.SIZE // 4)).reshape(
        d.N, -1
    )
    x = raw[:, 18:].reshape(d.N, cap.LENGTH, 4)
    lens = np.asarray([len(v) - 2 for v in d.inputs()])
    y = targets()
    train = np.flatnonzero(y[: d.TRAIN, 0] >= 0)
    if len(train) != 768:
        raise ValueError("Unmatched training histories")
    learned = learn(x[train], lens[train], y[train])
    files = install(
        head(c, BASE).read_bytes(), {k: v.tobytes() for k, v in learned.items()}
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    for a, v in files.items():
        head(c, a).write_bytes(v)
    pos = {BASE: raw[:, 17].astype(int)}
    for a in MAPS:
        w = np.frombuffer(head(c, a).read_bytes()[-4 * N :], dtype="<f4")
        pos[a] = locate(x, lens, w)
    pos[SHIFT] = (pos[JOINT] + 1) % lens
    scores = {a: location_scores(v, y) for a, v in pos.items()}
    print("Training, initial and reordered addresses", c, scores, flush=True)
    if cfg != config(c):
        raise ValueError("Changed calibration")
    STORE.save(
        marker(c),
        cfg,
        {"files": {a: checksum(head(c, a)) for a in EDITS}, "locations": scores},
        lambda p: checked(c, p),
    )


def job(c):
    from campaign import Work

    return Work(
        "subject-map-fit-" + c,
        marker(c),
        ("flock", ".local/readapt.lock", "./run-block-cut", "--subject-fit", c),
        (cap.marker(c), cap.runner.native(cap.runner.TOOLS).BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        fit(sys.argv[1])
