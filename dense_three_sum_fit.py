"""Teach the same comparison through two ways of changing the required amount."""

import math
from pathlib import Path

import dense_three_sum_cases as cases
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
base = cases.fit
t, prev, parent = base.t, base.prev, base.parent
ROOT, READY = cases.ROOT, cases.WEIGHTS
BASE, QUIET, SHORT, LONG, RESET = (
    base.BASE,
    base.QUIET,
    base.SHORT,
    base.LONG,
    base.RESET,
)
SHIFT, FIXED, REVERSE = EDITS = ("moved", "middle-only", "reversed")
ORDER = (BASE, QUIET, SHORT, LONG, *EDITS, RESET)


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown shifted edit")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "parent": read(base.READY)["digest"],
        "library": checksum(base.SCRIPT),
        "basis": checksum(prev.SCRIPT),
        "recording": read(cases.STATE)["digest"],
        "original": base.config(),
    }


def checked(file=READY):
    doc = base.teacher.store.load(file, config())
    ref = parent.path(QUIET).read_bytes()
    start = base.writer.checked()["offsets"][1]
    end = start + 8 * base.w.W
    if any(set(doc[k]) != set(EDITS) for k in ("files", "stats")) or len(
        set(doc["files"].values())
    ) != len(EDITS):
        raise ValueError("Missing controls")
    for name, sha in doc["files"].items():
        raw = path(name).read_bytes()
        if (
            raw == ref
            or len(raw) != len(ref)
            or sha != checksum(path(name))
            or raw[:start] != ref[:start]
            or raw[end:] != ref[end:]
        ):
            raise ValueError("Change outside value rows")
        m = doc["stats"][name]
        if (
            len(m) != 6
            or any(not 0 <= v < math.inf for v in m)
            or m[0] > 0.02
            or any(type(v) != int or v > cases.N for v in m[3:])
        ):
            raise ValueError("Invalid fit")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown transfer study")
    if arm not in EDITS:
        return base.deployment(arm)
    n, ref, files, v = base.deployment(QUIET)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def targets(qs, y):
    """Reuse the teacher replies. Keep the same amount of training in each arm."""
    import numpy as np

    index = {q.uid: i for i, q in enumerate(qs)}
    if len(index) != len(qs) or y.shape != (len(qs),):
        raise ValueError("Missing teacher output")
    which = [
        [i, index[q._replace(limit=1).uid], index[q._replace(limit=2 - q.limit).uid]]
        for i, q in enumerate(qs)
        if q.kind == "inventory"
    ]
    if len(which) * 2 != len(qs):
        raise ValueError("Expected both families")
    return y[np.asarray(which)]


def learn(h, a, u, extra, qs, y):
    import numpy as np

    more, features, up = extra
    wanted = targets(qs, y)
    obs = np.sum(features * up, axis=1)
    residual = np.vstack(
        (np.tile((y - np.sum(a * u, axis=1))[:, None], (1, 3)), wanted - obs[:, None])
    )
    weights = np.r_[
        [1 if q.kind == "parcel" else 0.5 for q in qs], np.full(len(more), 0.5)
    ]
    hh, aa = np.vstack((h, more)), np.vstack((a, features))

    # The solver scales ridge by the mean kernel diagonal. Match the original
    # penalty even when the added activations have a different norm.
    def energy(x, g):
        return np.mean(np.sum(x * x, axis=1) * np.sum(g * g, axis=1))

    weights *= energy(hh, aa) / energy(h, a)
    return prev.solve(hh, aa, residual, weights)


def run():
    if READY.exists():
        return checked()
    import numpy as np

    base.checked()
    cfg = config()
    qs, x, a, up, guard, after, original, scale, rows = base.coordinates()
    if [q for q in qs if q.kind == "inventory"] != cases.original(True):
        raise ValueError("Changed calibration order")
    y = base.targets(
        qs, base.decisions(base.teacher.SHORT), base.decisions(base.teacher.LONG)
    )[0][:, 1]
    extra, gate, values = parent.load(cases.recorder(), scale)
    start_rows = rows(parent.deployment(BASE)[2][1])
    delta = ((original - start_rows) * scale / 2).reshape(8, base.w.W).T
    g = prev.features(gate + extra @ delta[:, :4])
    u = values + extra @ delta[:, 4:]
    indices = [i for i, q in enumerate(qs) if q.kind == "inventory"]
    center = [j for j, i in enumerate(indices) if qs[i].limit == 1]
    same = [indices[i] for i in center]
    if (
        len(center) != 384
        or not np.array_equal(extra[center], x[same])
        or any(
            not np.allclose(left[center], right[same], atol=1e-10, rtol=1e-10)
            for left, right in ((g, a), (u, up))
        )
    ):
        raise ValueError("Repeated questions did not reproduce the same states")
    basis = prev.basis(guard, after)
    edits = learn(x @ basis, a, up, (extra @ basis, g, u), qs, y)
    start = base.writer.checked()["offsets"][1]
    src = parent.path(QUIET).read_bytes()
    doc = {"files": {}, "stats": {}}
    for arm, change in zip(EDITS, edits, strict=True):
        dw = basis @ change
        if np.max(abs(guard @ dw)) > 1e-7:
            raise ValueError("Protected command moved")
        saved = (original[1] + 2 * dw.T / scale).astype("<f2")
        if not np.isfinite(saved).all():
            raise ValueError("Invalid row")
        p = path(arm)
        p.write_bytes(src[:start] + saved.tobytes() + src[start + saved.nbytes :])
        actual = rows(p)
        if not np.array_equal(actual[0], original[0]) or not np.array_equal(
            actual[1], saved
        ):
            raise ValueError("Failed row verification")
        dw = ((actual[1] - original[1]) * scale / 2).T
        first = np.sum(a * (up + x @ dw), axis=1)
        moved = np.sum(g * (u + extra @ dw), axis=1)
        correct = first * y > 0
        stats = [
            float(np.max(abs(guard @ dw))),
            float(np.mean((after @ dw) ** 2) ** 0.5),
            float(np.mean((first[indices] - moved) ** 2) ** 0.5),
            int(correct.sum() - correct[indices].sum()),
            int(correct[indices].sum()),
            int(np.sum(moved * y[indices] > 0)),
        ]
        doc["files"][arm] = checksum(p)
        doc["stats"][arm] = stats
        print("Verified removal transfer", arm, stats, flush=True)
    base.checked()
    base.teacher.store.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "sum-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--sum-fit"),
        (base.READY, cases.STATE, cases.TRAIN),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
