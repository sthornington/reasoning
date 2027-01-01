"""Install signed 120B responses in four existing compact-model adapter rows."""

import math
from pathlib import Path

import dense_three_donor_guard as guard
import dense_three_donor_targets as transfer
import dense_three_offset_fit as parent
from binding_portable import checksum
from width_study import read

teacher, capture = transfer.teacher, guard.capture
ROOT, t = teacher.ROOT, teacher.t
w = parent.w
SCRIPT = Path(__file__)
READY = ROOT / "files.json"
BASE, RESET = parent.BASE, parent.RESET
EDITS = transfer.EDITS
ORDER = (BASE, *EDITS, RESET)


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown donor file")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "script": checksum(SCRIPT),
        "fit": checksum(Path(transfer.__file__)),
        "teacher": read(teacher.READY)["digest"],
        "training": read(capture.READY)["digest"],
        "guard": read(guard.READY)["digest"],
        "previous": read(parent.READY)["digest"],
        "file": parent.deployment(BASE)[1],
        "ridge": transfer.RIDGE,
        "site": teacher.SITE,
    }


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    old = parent.deployment(BASE)[2][1].read_bytes()
    start = parent.checked()["offset"]
    end = start + 8 * w.W
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["fit"]) != set(EDITS)
        or len({cfg["file"]["adapter"], *doc["files"].values()}) != 1 + len(EDITS)
        or not 0 < doc["rank"] <= guard.N
    ):
        raise ValueError("Missing donor file")
    for arm, sha in doc["files"].items():
        blob = path(arm).read_bytes()
        if (
            checksum(path(arm)) != sha
            or len(blob) != len(old)
            or blob[:start] != old[:start]
            or blob[end:] != old[end:]
        ):
            raise ValueError("Changed unrelated adapter data")
        stats = doc["fit"][arm]
        if (
            len(stats) != 7
            or not all(math.isfinite(v) and v >= 0 for v in stats)
            or stats[0] > capture.N
            or stats[3] > 0.05
            or stats[4] > stats[5] + 1e-9
        ):
            raise ValueError("Invalid donor measurements")
    return doc


def deployment(arm):
    if arm in (BASE, RESET):
        return parent.deployment(arm)
    n, ref, files, tag = parent.deployment(BASE)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), tag


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    _, ref, files, _ = parent.deployment(BASE)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float)
        for a in gg.GGUFReader(str(files[0])).tensors
        if a.name == w.N
    )
    before = next(
        a for a in gg.GGUFReader(str(files[1])).tensors if a.name == w.U + w.A
    )
    src = files[1].read_bytes()
    start = parent.checked()["offset"]
    if (
        before.data.shape != (4, w.W)
        or before.data.dtype != np.dtype("<f2")
        or before.data_offset != start
        or src[start : start + 8 * w.W] != before.data.tobytes()
    ):
        raise ValueError("Unexpected premise projection")

    def load(file, n):
        return (
            np.fromfile(file, dtype="<f4", count=n * (w.W + 12))
            .reshape(n, -1)
            .astype(float)
        )

    train = load(capture.checked(), capture.N)
    x, up, gate, active = np.split(train, [w.W, w.W + 4, w.W + 8], axis=1)
    protected = load(guard.recorder().checked(), guard.N)
    z = x / scale
    keep = protected[:, : w.W] / scale
    silu = gate * np.exp(-np.logaddexp(0.0, -gate))
    if (
        not np.allclose(np.linalg.norm(z, axis=1), 1, atol=0.01)
        or not np.allclose(np.linalg.norm(keep, axis=1), 1, atol=0.01)
        or not np.allclose(silu * up, active, rtol=2e-4, atol=2e-4)
    ):
        raise ValueError("Inconsistent states")
    qs = teacher.data.questions(teacher.data.TRAIN)
    labels = transfer.targets(qs, teacher.questions(), teacher.checked())
    shifts, goal, rank = transfer.solve(z, up.mean(axis=1), keep, labels)
    stats, sha = {}, {}
    signs = np.array([1, 1, -1, -1])
    for i, arm in enumerate(EDITS):
        delta = shifts[:, i]
        update = before.data.astype(float) + 2 * delta / scale
        stored = update.astype("<f2")
        if not np.isfinite(stored).all():
            raise ValueError("Row overflow")
        path(arm).write_bytes(
            src[:start] + stored.tobytes() + src[start + stored.nbytes :]
        )
        saved = next(
            a.data for a in gg.GGUFReader(str(path(arm))).tensors if a.name == w.U + w.A
        )
        if not np.array_equal(saved, stored):
            raise ValueError("Adapter failed reload")
        change = (saved.astype(float) - before.data.astype(float)) / 2
        projected = up + x @ change.T
        drift = protected[:, : w.W] @ change.T
        error = np.linalg.norm(change * scale - delta, axis=1) / np.linalg.norm(delta)
        stats[arm] = [
            int(np.sum(projected.mean(1) * goal[:, i] > 0)),
            float(np.sqrt(np.mean((projected.mean(1) - goal[:, i]) ** 2))),
            float(np.linalg.norm(delta)),
            float(error.max()),
            float(np.sqrt(np.mean(drift**2))),
            float(np.abs(drift).max()),
            float(np.sqrt(np.mean(((silu * projected) @ signs) ** 2))),
        ]
        sha[arm] = checksum(path(arm))
        print("Saved four rows", arm, stats[arm], flush=True)
    t.j.c.save(READY, cfg, {"files": sha, "fit": stats, "rank": rank}, checked)


def job():
    from campaign import Work

    return Work(
        "premise-donor-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--premise-donor-fit",
        ),
        (teacher.READY, guard.READY, parent.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
