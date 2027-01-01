"""Separate response to a change of evidence from within-problem variation."""

import math
from pathlib import Path

import dense_three_gap_transplant as tx
import dense_three_preference_fit as guard
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = tx.fit.ROOT / "evidence-modes"
READY = ROOT / "files.json"
tail = guard.parent
source = tail.writer.donor
w, teacher = tail.w, source.teacher
BASE, RESET = tx.fit.MATCH, tx.fit.RESET
FULL, FIRST, REST, RANDOM, NULL = EDITS = ("ridge", "first", "rest", "random", "null")
ORDER = BASE, *EDITS, RESET
RIDGE, SEED = 0.01, 310467
N, RANK = 96, 24


def contrasts(qs):
    """Columns can be reordered. Each row measures one difference averaged over six codes/rules."""
    import numpy as np

    groups = sorted({q.group for q in qs})
    pos = {(q.group, q.side, q.direction, q.code): i for i, q in enumerate(qs)}
    if len(pos) != len(qs) or len(qs) != 12 * len(groups) or not groups:
        raise ValueError("Incomplete paired calibration")
    d = np.zeros((len(groups), len(qs)))
    for r, group in enumerate(groups):
        for a in (0, 1):
            for b in (0, 1):
                for code in ("word", "ab", "ba"):
                    k = (group, a, b, code)
                    if k not in pos:
                        raise ValueError("Unknown code or condition")
                    d[r, pos[k]] = (1 - 2 * a) / math.sqrt(12)
    if not np.allclose(d @ d.T, np.eye(len(d))):
        raise ValueError("Contrasts are not orthonormal")
    return d


def solve(x, u, y, d, rank, seed=SEED):
    """Whiten by the complement of the evidence contrasts, then sort by response."""
    import numpy as np

    n, p = x.shape
    if (
        d.shape[1] != n
        or not 0 < rank < len(d)
        or u.shape != (n,)
        or y.shape != (n,)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(u))
        or not np.all(np.isfinite(y))
        or not np.any(y)
        or not np.allclose(d @ d.T, np.eye(len(d)))
        or not np.allclose(d.T @ (d @ y), y)
    ):
        raise ValueError("Inconsistent contrast design")
    lam = RIDGE * np.sum(x * x) / n
    a = d @ x
    q = x - d.T @ a
    h = q.T @ q + lam * np.eye(p)
    # Minimize response outside the selected contrasts. Reuse this offset for every arm.
    step = np.linalg.solve(h, np.column_stack((-q.T @ u, a.T)))
    zero, inv = step[:, 0], step[:, 1:]
    energy, v = np.linalg.eigh(a @ inv)
    energy, v = energy[::-1], v[:, ::-1]
    if energy[-1] <= 1e-12 or not np.isfinite(energy).all():
        raise ValueError("Missing evidence modes")
    # Choose a sign convention so a fixed random combination is reproducible.
    v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(len(v))])
    directions = inv @ (v / np.sqrt(energy))
    if not np.allclose(directions.T @ h @ directions, np.eye(len(d)), atol=1e-7):
        raise ValueError("Whitening mismatch")
    z = a @ directions
    rhs = d @ (y - u) - a @ zero
    random = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(d), rank)))[0]
    ident = np.eye(len(d))
    edits = {NULL: zero}
    for arm, s in [
        (FULL, ident),
        (FIRST, ident[:, :rank]),
        (REST, ident[:, rank:]),
        (RANDOM, random),
    ]:
        m = z @ s
        edits[arm] = zero + (directions @ s) @ np.linalg.solve(
            m.T @ m + np.eye(s.shape[1]), m.T @ rhs
        )
    # Cross-check both the direct normal equations and the complement, independently.
    full = edits[FULL]
    grad = x.T @ (u + x @ full - y) + lam * full
    if np.linalg.norm(grad) > 1e-7 * max(
        1, np.linalg.norm(x.T @ (y - u))
    ) or not np.allclose(edits[FIRST] + edits[REST] - zero, full, atol=1e-7):
        raise ValueError("Sorted modes lost part of the ordinary fit")
    weights = (v.T @ (d @ y)) ** 2 / float(y @ y)
    return edits, energy, weights


def fit(qs, x, u, y):
    import numpy as np

    d = contrasts(qs)
    if len(d) != N:
        raise ValueError("Unexpected number of presentations")
    edits, energy, weights = solve(x, u, y, d, RANK)
    folds = np.array([int(q.group.split("-")[-1]) % 4 for q in qs])
    predicted = {a: np.full(len(qs), np.nan) for a in EDITS}
    for i in range(4):
        keep = folds != i
        train = [q for q, b in zip(qs, keep, strict=True) if b]
        if len(train) * 4 != len(qs) * 3:
            raise ValueError("Unbalanced grouping")
        partial, _, _ = solve(
            x[keep], u[keep], y[keep], contrasts(train), RANK * 3 // 4
        )
        for arm in EDITS:
            predicted[arm][~keep] = u[~keep] + x[~keep] @ partial[arm]
    metrics = {}
    for a, values in predicted.items():
        ok = values * y > 0
        if not np.isfinite(values).all():
            raise ValueError("Missing held-out predictions")
        metrics[a] = [
            int(ok.sum()),
            int(((d @ values) * (d @ y) > 0).sum()),
            int((np.abs(d) @ (~ok).astype(float) == 0).sum()),
        ]
    return edits, energy, weights, metrics


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown sorted fit")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "script": checksum(SCRIPT),
        "scripts": [
            checksum(p)
            for p in (
                guard.SCRIPT,
                tail.SCRIPT,
                source.SCRIPT,
                Path(source.transfer.__file__),
                tx.SCRIPT,
            )
        ],
        "late": read(tx.fit.READY)["digest"],
        "data": {
            k: read(v.READY)["digest"]
            for k, v in tail.sources().items()
            if k in ("prior", "guard", "after")
        },
        "teacher": read(teacher.READY)["digest"],
        "original": source.deployment(source.BASE)[1],
        "rank": RANK,
        "ridge": RIDGE,
        "seed": SEED,
    }


def checked(file=READY):
    doc = tx.cut.parent.STORE.load(file, config())
    if (
        any(set(doc[k]) != set(EDITS) for k in ("files", "cv", "stats"))
        or len(set(doc["files"].values())) != len(EDITS)
        or len(doc["energy"]) != N
        or len(doc["weights"]) != N
        or any(not 0 < v < math.inf for v in doc["energy"])
        or sorted(doc["energy"], reverse=True) != doc["energy"]
        or any(not 0 <= v <= 1 for v in doc["weights"])
        or not math.isclose(sum(doc["weights"]), 1, abs_tol=1e-7)
    ):
        raise ValueError("Incomplete sorted fit")
    src = tx.fit.path(BASE).read_bytes()
    offsets = doc["offsets"]
    gate = doc_gate()
    for arm, sha in doc["files"].items():
        raw = path(arm).read_bytes()
        parts = [raw[o : o + 8 * w.W] for o in offsets]
        if (
            checksum(path(arm)) != sha
            or tail.writer.replace(src, offsets, parts) != raw
            or parts[0] != gate
            or raw == src
        ):
            raise ValueError("Changed another weight or gate")
        correct, ordered, all12 = doc["cv"][arm]
        norm, drift, rounding, agree = doc["stats"][arm]
        if not (
            0 <= ordered <= N
            and 0 <= all12 * 12 <= correct <= 12 * N
            and 0 <= agree <= 12 * N
            and 0 < norm < math.inf
            and 0 <= drift < math.inf
            and 0 <= rounding < 0.05
        ):
            raise ValueError("Invalid training checks")
    return doc


def doc_gate():
    pos = tail.writer.checked()["offsets"][0]
    return source.deployment(source.BASE)[2][1].read_bytes()[pos : pos + 8 * w.W]


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown deployment")
    n, ref, files, v = tx.fit.deployment(BASE)
    if arm in (BASE, RESET):
        return n, ref, files, v
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = bit_tensors.library()
    parent = source.deployment(source.BASE)
    small = tx.fit.deployment(BASE)
    original = tx.fit.deployment(tx.fit.BASE)
    for _, ref, files, _ in (parent, small, original):
        tx.cut.depth.tr.r.t.a.verify(ref, files)

    def tensors(path):
        return {v.name: v for v in gg.GGUFReader(str(path)).tensors}

    main = tensors(parent[2][1])
    long = tensors(original[2][1])
    short = tensors(small[2][1])
    if (
        parent[1]["model"] != original[1]["model"]
        or set(main) != set(long)
        or {k for k in main if main[k].data.tobytes() != long[k].data.tobytes()}
        != set(tx.ROWS)
        or any(long[k].data.tobytes() != short[k].data.tobytes() for k in tx.ROWS)
    ):
        raise ValueError("Wrong comparison parent")
    gate, up = tx.ROWS
    offsets = [int(short[k].data_offset) for k in tx.ROWS]
    if (
        offsets[0] == offsets[1]
        or any(
            main[k].data.shape != (4, w.W) or main[k].data.dtype.str != "<f2"
            for k in tx.ROWS
        )
        or any(
            int(main[k].data_offset) != o
            for k, o in zip(tx.ROWS, tail.writer.checked()["offsets"], strict=True)
        )
    ):
        raise ValueError("Unexpected comparison rows")
    scale = np.sqrt(w.W) * tensors(parent[2][0])[w.N].data.reshape(-1).astype(float)
    panels = {
        k: tail.load(v, scale)
        for k, v in tail.sources().items()
        if k in ("prior", "guard", "after")
    }
    x, _, values = panels["prior"]
    u = values.mean(1)
    keep = panels["guard"][0]
    basis = guard.basis(keep, panels["after"][0])
    qs = teacher.data.questions(teacher.data.TRAIN)
    y = source.transfer.targets(qs, teacher.questions(), teacher.checked())[:, 1]
    y *= np.sqrt((u @ u) / (y @ y))
    edits, energy, weights, metrics = fit(qs, x @ basis, u, y)
    doc = {
        "energy": energy.tolist(),
        "weights": weights.tolist(),
        "cv": metrics,
        "offsets": offsets,
        "files": {},
        "stats": {},
    }
    src = small[2][1].read_bytes()
    print("Teacher energy in leading quarter", float(sum(weights[:RANK])), flush=True)
    for arm in EDITS:
        step = basis @ edits[arm]
        if np.max(abs(keep @ step)) > 1e-6:
            raise ValueError("Training command interference")
        rows = (main[up].data.astype(float) + 2 * step / scale).astype("<f2")
        parts = [main[gate].data.tobytes(), rows.tobytes()]
        path(arm).write_bytes(tail.writer.replace(src, offsets, parts))
        new = tensors(path(arm))
        if set(new) != set(short) or any(
            t.data.tobytes()
            != (parts[tx.ROWS.index(k)] if k in tx.ROWS else short[k].data.tobytes())
            for k, t in new.items()
        ):
            raise ValueError("Altered another tensor")
        actual = (new[up].data.astype(float) - main[up].data.astype(float)) * scale / 2
        drift = float(np.max(abs(keep @ actual.T)))
        err = float(
            np.max(np.linalg.norm(actual - step, axis=1) / np.linalg.norm(step))
        )
        doc["stats"][arm] = [
            float(np.linalg.norm(step)),
            drift,
            err,
            int(np.sum((u + x @ actual.mean(0)) * y > 0)),
        ]
        doc["files"][arm] = checksum(path(arm))
        print("Verified sorted rows", arm, metrics[arm], doc["stats"][arm], flush=True)
    tx.cut.parent.STORE.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "mode-build",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--sort-evidence"),
        (tx.fit.READY, source.READY, tail.READY, teacher.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
