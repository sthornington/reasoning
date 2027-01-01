"""Factor the instruction and answer code separately from the teacher's premise."""

import math
from functools import cache
from pathlib import Path

import dense_three_mux_fit as writer
from binding_portable import checksum
from width_study import read

source, mux, parent = writer.donor, writer.mux, writer.parent
guard, w, t = source.guard, source.w, source.t
SCRIPT = Path(__file__)
ROOT = source.ROOT / "rule-code"
READY = ROOT / "fit.json"
BASE, DONOR, RESET = source.BASE, source.transfer.SWAP, source.RESET
FACTOR, UNIT, JOINT, SINGLE = EDITS = ("factor", "unit", "joint", "single")
ORDER = BASE, DONOR, *EDITS, RESET


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown factor treatment")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "solver": checksum(Path(mux.__file__)),
        "writer": checksum(writer.SCRIPT),
        "transfer": read(source.READY)["digest"],
        "training": read(source.capture.READY)["digest"],
        "guard": read(guard.READY)["digest"],
        "teacher": read(source.teacher.READY)["digest"],
        "previous": read(writer.READY)["digest"],
        "original": parent.deployment(BASE)[1],
        "ridge": mux.RIDGE,
    }


def goals(qs, premise, margin):
    """No answer key. The output convention and instruction orientation are supplied in training."""
    import numpy as np

    if (
        len(qs) != len(premise)
        or margin.shape != premise.shape
        or premise.ndim != 1
        or not np.isfinite(margin).all()
        or not np.isfinite(premise).all()
        or not np.any(margin)
    ):
        raise ValueError("Missing transfer examples")
    rule = np.array([2 * q.direction - 1 for q in qs])
    code = np.array([-1 if q.code == "ba" else 1 for q in qs])
    if not all(q.code in ("word", "ab", "ba") for q in qs) or np.any(abs(rule) != 1):
        raise ValueError("Unknown answer convention")
    factor = 0.75 * np.column_stack(
        (rule + code, -rule - code, rule - code, code - rule)
    )
    single = 0.5 * (rule * code)[:, None] * mux.SIGNS
    signs = np.sign(margin)
    unit = signs * np.sqrt(np.mean(premise**2) / np.mean(signs**2))
    return factor, single, unit


def projection(qs, z, gate, up, keep, margin):
    import numpy as np

    factor, single, unit = goals(qs, up.mean(1), margin)
    clean, rank = mux.residual(z, keep)
    # The target is a shared mean change. Other rows retain their relative differences.
    rhs = np.column_stack((factor - gate, single - gate, unit - up.mean(1)))
    delta = mux.solve(clean, rhs)
    if np.max(abs(keep @ delta)) > 1e-6:
        raise ValueError("Protected command drift")
    fold = np.array([int(q.group.split("-")[-1]) % 4 for q in qs])
    pred = np.zeros_like(rhs)
    for i in range(4):
        test = fold == i
        if test.sum() * 4 != len(qs):
            raise ValueError("Unbalanced folds")
        pred[test] = z[test] @ mux.solve(clean[~test], rhs[~test])
    desired = np.sign(single[:, 0])
    stats = {}
    for tag, g in (
        ("old", gate),
        ("factor", gate + pred[:, :4]),
        ("single", gate + pred[:, 4:8]),
    ):
        right = mux.signal(g, np.ones_like(g)) * desired > 0
        stats[tag] = [
            int(right.sum()),
            int(
                sum(
                    v
                    for v, q in zip(right, qs, strict=True)
                    if q.group.split("-")[1] == "words"
                )
            ),
        ]
    return (delta[:, :4].T, delta[:, 4:8].T, np.tile(delta[:, 8], (4, 1))), rank, stats


def variants(base, previous, factor, single, unit):
    return {
        FACTOR: (factor, previous[1]),
        UNIT: (base[0], unit),
        JOINT: (factor, unit),
        SINGLE: (single, unit),
    }


@cache
def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    offsets = writer.checked()["offsets"]
    src = parent.deployment(BASE)[2][1].read_bytes()
    before = source.path(DONOR).read_bytes()

    def rows(blob):
        return tuple(blob[o : o + 8 * w.W] for o in offsets)

    if (
        doc["rank"] != source.checked()["rank"]
        or set(doc["files"]) != set(EDITS)
        or len(
            {
                *doc["files"].values(),
                checksum(source.path(DONOR)),
                cfg["original"]["adapter"],
            }
        )
        != len(EDITS) + 2
        or set(doc["cv"]) != {"old", "factor", "single"}
        or any(not 0 <= b <= 384 or not b <= a <= 1152 for a, b in doc["cv"].values())
        or len(doc["drift"]) != 3
        or any(not math.isfinite(v) or v < 0 for v in doc["drift"])
    ):
        raise ValueError("Invalid factor transfer")
    files = {k: path(k).read_bytes() for k in EDITS}
    expected = variants(
        rows(src),
        rows(before),
        rows(files[JOINT])[0],
        rows(files[SINGLE])[0],
        rows(files[JOINT])[1],
    )
    for arm, pair in expected.items():
        if doc["files"][arm] != checksum(path(arm)) or files[arm] != writer.replace(
            src, offsets, pair
        ):
            raise ValueError("Unexpected change outside assigned rows")
    return doc


def deployment(arm):
    if arm in (BASE, DONOR, RESET):
        return source.deployment(arm)
    n, ref, files, tag = parent.deployment(BASE)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), tag


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    import bit_tensors

    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    gg = bit_tensors.library()
    _, ref, files, _ = parent.deployment(BASE)
    t.t.c.tr.r.t.a.verify(ref, files)
    source.checked()
    offsets = writer.checked()["offsets"]
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float)
        for a in gg.GGUFReader(str(files[0])).tensors
        if a.name == w.N
    )
    src = files[1].read_bytes()

    def rows(blob):
        return tuple(blob[o : o + 8 * w.W] for o in offsets)

    old = rows(src)
    previous = rows(source.path(DONOR).read_bytes())
    if old[0] != previous[0]:
        raise ValueError("Incorrect reference gate")

    def load(file, n):
        return (
            np.fromfile(file, dtype="<f4", count=n * (w.W + 12))
            .reshape(n, -1)
            .astype(float)
        )

    x, up, gate, active = np.split(
        load(source.capture.checked(), source.capture.N),
        [w.W, w.W + 4, w.W + 8],
        axis=1,
    )
    protected = load(guard.recorder().checked(), guard.N)[:, : w.W]
    if not np.allclose(mux.signal(gate, up), active @ mux.SIGNS, rtol=2e-4, atol=2e-4):
        raise ValueError("Inconsistent activation")
    teacher = source.teacher
    qs = teacher.data.questions(teacher.data.TRAIN)
    margin = source.transfer.targets(qs, teacher.questions(), teacher.checked())[:, 1]
    deltas, rank, cv = projection(qs, x / scale, gate, up, protected / scale, margin)
    stored = []
    drift = []
    for value, delta in zip((old[0], old[0], old[1]), deltas, strict=True):
        orig = np.frombuffer(value, dtype="<f2").reshape(4, -1).astype(float)
        change = (orig + 2 * delta / scale).astype("<f2")
        if not np.isfinite(change).all():
            raise ValueError("Row overflow")
        drift.append(
            float(np.sqrt(np.mean((protected @ ((change - orig) / 2).T) ** 2)))
        )
        stored.append(change.tobytes())
    hashes = {}
    for arm, pair in variants(old, previous, *stored).items():
        path(arm).write_bytes(writer.replace(src, offsets, pair))
        tables = {a.name: a for a in gg.GGUFReader(str(path(arm))).tensors}
        if any(
            tables[k + w.A].data.tobytes() != want
            for k, want in zip((w.G, w.U), pair, strict=True)
        ):
            raise ValueError("Row reload failed")
        hashes[arm] = checksum(path(arm))
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(
        READY, cfg, {"rank": rank, "files": hashes, "cv": cv, "drift": drift}, checked
    )
    print("Verified gate and premise controls", cv, drift, flush=True)


def job():
    from campaign import Work

    return Work(
        "premise-word-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--premise-word-fit"),
        (writer.READY, source.READY, source.capture.READY, guard.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
