"""Separate the linear contribution of each teacher task to the four value rows."""

import math
from pathlib import Path

import dense_three_gap_fresh as fresh
import dense_three_modes as prior
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "components"
READY = ROOT / "changes.json"
KINDS = fresh.panel.FAMILIES
BASE, RESET = prior.FULL, prior.RESET
EQUAL, ISOLATE, MIX, UNIT, REMOVE = EDITS = (
    "equal",
    "isolate",
    "mixed",
    "sign",
    "no-parcel",
)
ORDER = (BASE, *EDITS, RESET)
SEED = 1857139


def groups(qs):
    """Mixed groups contain whole problems and equal numbers of each task."""
    import numpy as np

    rng = np.random.default_rng(SEED)
    real = np.array([KINDS.index(q.kind) for q in qs])
    nums = np.array([int(q.group.rsplit("-", 1)[1]) for q in qs])
    if set(nums.tolist()) != set(range(8)):
        raise ValueError("Expected eight underlying problems per family")
    # Permute a Latin square, once for each half. A group has two whole
    # problems per family and two per fold, regardless of prompt order.
    kind_order, fold_order = rng.permutation(4), rng.permutation(4)
    shift = int(rng.integers(1, 4))
    mixed = (kind_order[real] + fold_order[nums % 4] + shift * (nums // 4)) % 4
    folds = nums % 4
    for ids in (real, mixed):
        if any((ids[folds == k] == j).sum() != 72 for k in range(4) for j in range(4)):
            raise ValueError("Unbalanced task split")
    return real, mixed, folds


def coefficients(h, u, v, real, mixed):
    """Solve joint ridge and the matched constrained normal equations."""
    import numpy as np

    n = len(h)
    if (
        h.ndim != 2
        or n > h.shape[1]
        or any(a.shape != (n,) for a in (u, v, real, mixed))
        or any(not np.isfinite(a).all() for a in (u, v, h))
        or any(set(x.tolist()) != set(range(4)) for x in (real, mixed))
    ):
        raise ValueError("Wrong task coordinates")
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    target = rms(u)
    scales = np.array([rms(v[real == i]) for i in range(4)])
    if target <= 0 or np.min(scales) <= 0:
        raise ValueError("Missing teacher variation")
    y = v * (target / rms(v))
    balanced = v * (target / scales[real])
    signs = np.sign(v) * (target / rms(np.sign(v)))
    kernel = h @ h.T
    lam = prior.RIDGE * kernel.trace() / n
    source = np.column_stack([y * (real == i) for i in range(4)])
    full = kernel + lam * np.eye(n)
    cols = h.T @ np.linalg.solve(full, np.column_stack((-u, source, balanced, signs)))
    offset = cols[:, 0]
    com = cols[:, 1:5]
    ridge = offset + com.sum(1)
    if not np.allclose(ridge, h.T @ np.linalg.solve(full, y - u), rtol=1e-7, atol=1e-7):
        raise ValueError("Inexact decomposition")
    edits = {
        BASE: ridge,
        EQUAL: offset + cols[:, 5],
        UNIT: offset + cols[:, 6],
        REMOVE: ridge - com[:, KINDS.index("parcel")],
    }
    for label, ids in ((ISOLATE, real), (MIX, mixed)):
        total = offset.copy()
        for i in range(4):
            active = ids == i
            if active.sum() * 4 != n:
                raise ValueError("Unbalanced constraints")
            system = kernel.copy()
            system.flat[:: n + 1] += lam * active
            change = h.T @ np.linalg.solve(system, balanced * active)
            if np.max(abs(h[~active] @ change)) > 1e-6:
                raise ValueError("Leaked contribution outside the assigned task")
            total += change
        edits[label] = total
    return edits, com


def study(qs, h, u, v):
    import numpy as np

    real, mixed, folds = groups(qs)
    prediction = {k: np.full(len(qs), np.nan) for k in ORDER[:-1]}
    spill = np.full((len(qs), 4), np.nan)
    for fold in range(4):
        test = folds == fold
        updates, com = coefficients(*(arr[~test] for arr in (h, u, v, real, mixed)))
        for k, w in updates.items():
            prediction[k][test] = u[test] + h[test] @ w
        spill[test] = h[test] @ com
    if not np.isfinite(spill).all():
        raise ValueError("Missing component")
    matrix = {}
    calibration = {}
    d = prior.contrasts(qs)
    for i, kind in enumerate(KINDS):
        part = real == i
        matrix[kind] = [
            float(np.sqrt(np.mean(v[part] ** 2))),
            float(np.sum(v[part] ** 2) / (v @ v)),
            *np.sqrt(np.mean(spill[part] ** 2, axis=0)).tolist(),
        ]
    for k, p in prediction.items():
        if not np.isfinite(p).all():
            raise ValueError("Missing prediction")
        ok = p * v > 0
        calibration[k] = [
            int(ok.sum()),
            int(np.sum((d @ p) * (d @ v) > 0)),
            int(np.sum(abs(d) @ (~ok).astype(float) == 0)),
            *(int(ok[real == i].sum()) for i in range(4)),
        ]
    return coefficients(h, u, v, real, mixed)[0], matrix, calibration


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(prior.SCRIPT),
        "ridge": read(prior.READY)["digest"],
        "teacher": read(prior.teacher.READY)["digest"],
        "seed": SEED,
        "tasks": list(KINDS),
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown component edit")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY):
    doc = fresh.cut.parent.STORE.load(file, config())
    old = prior.path(BASE).read_bytes()
    start = read(prior.READY)["data"]["offsets"][1]
    end = start + 8 * prior.w.W
    if (
        set(doc["matrix"]) != set(KINDS)
        or set(doc["cv"]) != set(ORDER[:-1])
        or any(set(doc[k]) != set(EDITS) for k in ("files", "checks"))
        or len(set(doc["files"].values())) != len(EDITS)
        or not 0 < start < end <= len(old)
    ):
        raise ValueError("Missing measurements")
    for k, sha in doc["files"].items():
        raw = path(k).read_bytes()
        norm, err, drift = doc["checks"][k]
        if (
            sha != checksum(path(k))
            or len(raw) != len(old)
            or raw == old
            or raw[:start] != old[:start]
            or raw[end:] != old[end:]
            or not (0 < norm < math.inf and 0 <= err < 0.05 and 0 <= drift < math.inf)
        ):
            raise ValueError("Invalid saved rows")
    for vals in doc["matrix"].values():
        if len(vals) != 6 or not all(0 <= x < math.inf for x in vals):
            raise ValueError("Wrong spill measurements")
    for a, b, c, *counts in doc["cv"].values():
        if (
            len(counts) != 4
            or a != sum(counts)
            or not 0 <= 12 * c <= a <= 1152
            or not 0 <= b <= 96
        ):
            raise ValueError("Invalid prediction count")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown component treatment")
    n, ref, files, tag = prior.deployment(BASE)
    if arm in (BASE, RESET):
        return n, ref, files, tag
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), tag


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    gg = bit_tensors.library()
    source = prior.source
    w = prior.w
    frozen = prior.checked()
    t = prior.tail
    _n, ref, files, _ = source.deployment(source.BASE)
    fresh.cut.depth.tr.r.t.a.verify(ref, files)
    scale = np.sqrt(w.W) * next(
        z.data.reshape(-1).astype(float)
        for z in gg.GGUFReader(str(files[0])).tensors
        if z.name == w.N
    )
    panels = {
        k: t.load(rec, scale)
        for k, rec in t.sources().items()
        if k in ("guard", "prior", "after")
    }
    x, _, values = panels["prior"]
    keep = panels["guard"][0]
    basis = prior.guard.basis(keep, panels["after"][0])
    qs = prior.teacher.data.questions(prior.teacher.data.TRAIN)
    labels = source.transfer.targets(
        qs, prior.teacher.questions(), prior.teacher.checked()
    )[:, 1]
    edits, matrix, cv = study(qs, x @ basis, values.mean(1), labels)
    print("Held-out component RMS", matrix, flush=True)
    print("Held-out agreements", cv, flush=True)
    start = frozen["offsets"][1]
    end = start + 8 * w.W
    src = prior.path(BASE).read_bytes()
    up = t.writer.checked()["offsets"][1]
    initial = (
        np.fromfile(files[1], dtype="<f2", offset=up, count=4 * w.W)
        .reshape(4, w.W)
        .astype(float)
    )
    doc = {"files": {}, "checks": {}, "cv": cv, "matrix": matrix}
    ROOT.mkdir(parents=True, exist_ok=True)
    for a in ORDER[:-1]:
        change = basis @ edits[a]
        if np.max(abs(keep @ change)) > 1e-6:
            raise ValueError("Unprotected command prefix")
        stored = (initial + 2 * change / scale).astype("<f2")
        if a == BASE:
            if stored.tobytes() != src[start:end]:
                raise ValueError("Failed to reproduce the deployed ridge rows")
            print("Reconstructed all four reference rows exactly", flush=True)
            continue
        path(a).write_bytes(src[:start] + stored.tobytes() + src[end:])
        saved = next(
            z.data for z in gg.GGUFReader(str(path(a))).tensors if z.name == w.U + w.A
        )
        if not np.array_equal(saved, stored):
            raise ValueError("Wrong value rows")
        applied = (saved.astype(float) - initial) * scale / 2
        norm = np.linalg.norm(change)
        doc["files"][a] = checksum(path(a))
        doc["checks"][a] = [
            float(norm),
            float(np.max(np.linalg.norm(applied - change, axis=1) / norm)),
            float(np.max(abs(keep @ applied.T))),
        ]
    fresh.cut.parent.STORE.save(READY, cfg, doc, checked)
    print("Verified", len(EDITS), "component edits", flush=True)


def job():
    from campaign import Work

    return Work(
        "component-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--component-fit"),
        (prior.READY, prior.teacher.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
