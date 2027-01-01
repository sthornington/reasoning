"""Split a comparison into its midpoint and its change across two cutoffs."""

import math
from pathlib import Path

import dense_three_cutoff_report as pairs
import dense_three_selection_fit as earlier
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
prev, teacher = earlier.prev, earlier.teacher
parent, t, w = prev.parent, prev.t, prev.w
ROOT = prev.ROOT / "cutoff"
READY = ROOT / "weights.json"
BASE, QUIET, BOOST, RESET = prev.BASE, prev.QUIET, prev.BOOST, prev.RESET
CENTER, SLOPE, BOTH, REVERSE = EDITS = ("midpoint", "slope", "joint-cut", "reverse-cut")
ORDER = (BASE, QUIET, BOOST, *EDITS, RESET)
AMPLITUDE = 0.25


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown cutoff edit")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "solver": checksum(prev.SCRIPT),
        "pairs": checksum(Path(pairs.__file__)),
        "calibration": read(teacher.READY)["digest"],
        "inputs": prev.config(),
        "parent": parent.checked()["files"][QUIET],
        "gain": AMPLITUDE,
    }


def checked(file=READY):
    doc = t.j.c.load(file, config())
    original = parent.path(QUIET).read_bytes()
    start = parent.writer.checked()["offsets"][1]
    stop = start + 8 * w.W
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["stats"]) != set(EDITS)
        or len(set(doc["files"].values())) != len(EDITS)
    ):
        raise ValueError("Incomplete cutoff controls")
    for arm, sha in doc["files"].items():
        p = path(arm)
        data = p.read_bytes()
        if (
            checksum(p) != sha
            or original == data
            or len(original) != len(data)
            or data[:start] != original[:start]
            or data[stop:] != original[stop:]
        ):
            raise ValueError("Unexpected change outside four value rows")
        stats = doc["stats"][arm]
        if (
            len(stats) != 8
            or not all(math.isfinite(x) and x >= 0 for x in stats)
            or stats[0] > 0.02
            or max(stats[4:]) > 384
        ):
            raise ValueError("Invalid cutoff projection")
    return doc


def deployment(arm):
    if arm not in EDITS:
        if arm not in ORDER:
            raise ValueError("Unknown cutoff file")
        return prev.deployment(arm)
    n, ref, files, v = prev.deployment(QUIET)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def target(qs, signal, reference, scale=AMPLITUDE):
    """No answer labels. Map each word-format pair to all three output encodings."""
    import numpy as np

    if len(signal) != len(qs) or not np.isfinite(signal).all() or scale <= 0:
        raise ValueError("Missing student signals")
    values = np.empty((len(qs), 4))
    seen = set()
    for group in pairs.triples(qs, verify_answers=False).values():
        for lo, mid, hi in group:
            a, b = qs[lo], qs[hi]
            key1, key2 = ((*q.uid[:-1], "word") for q in (a, b))
            seen.update((key1, key2))
            if key1 not in reference or key2 not in reference:
                raise ValueError("Incomplete paired teacher evidence")
            bias = (signal[lo] + signal[hi]) / 2
            change = (signal[lo] - signal[hi]) / 2
            desired = (
                scale
                * (reference[key1] - reference[key2])
                / 2
                * (-1 if a.code == "ba" else 1)
            )
            for i, sign in ((lo, 1), (mid, 0), (hi, -1)):
                diff = sign * (desired - change)
                values[i] = (-bias, diff, diff - bias, -diff - bias)
    if not np.isfinite(values).all() or seen != {
        uid for uid in reference if uid[5] != 1
    }:
        raise ValueError("Mismatched transfer")
    return values


def anchors():
    doc = teacher.teacher().checked()
    return {
        q.uid: math.tanh((a + b) / 4)
        for q, a, b in zip(
            teacher.questions(), doc[teacher.BASE], doc[teacher.RESET], strict=True
        )
    }


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    _, ref, files, _ = prev.deployment(QUIET)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()

    def rows(p):
        bank = {v.name: v.data for v in gg.GGUFReader(str(p)).tensors}
        return np.stack([bank[k + w.A] for k in (w.G, w.U)]).astype(float)

    scale = math.sqrt(w.W) * next(
        v.data.reshape(-1).astype(float)
        for v in gg.GGUFReader(str(files[0])).tensors
        if v.name == w.N
    )
    original = rows(files[1])
    base = rows(parent.deployment(BASE)[2][1])
    delta = ((original - base) * scale / 2).reshape(8, w.W).T
    panels = {k: parent.load(rec, scale) for k, rec in parent.sources().items()}
    kinds = teacher.data.cases.FAMILIES
    qs = [q for kind in kinds for q in teacher.data.questions() if q.kind == kind]
    if len(qs) != 2304 or len({q.uid for q in qs}) != 2304:
        raise ValueError("Unexpected cases")
    x, g, u = [np.vstack([panels[k][j] for k in kinds]) for j in range(3)]
    gate, up = g + x @ delta[:, :4], u + x @ delta[:, 4:]
    guard, after = panels["guard"][0], panels["after"][0]
    b = prev.basis(guard, after)
    before = parent.mux.signal(gate, up)
    shifts = target(qs, before, anchors())
    features = prev.features(gate)
    changes = prev.solve(x @ b, features, shifts, np.ones(len(x)))
    src = files[1].read_bytes()
    start = parent.writer.checked()["offsets"][1]
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {"files": {}, "stats": {}}
    groups = pairs.triples(qs, verify_answers=False)

    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    for j, (arm, change) in enumerate(zip(EDITS, changes, strict=True)):
        correction = b @ change
        if np.max(abs(guard @ correction)) > 1e-7:
            raise ValueError("Changed protected states")
        saved = (original[1] + 2 * correction.T / scale).astype("<f2")
        if not np.isfinite(saved).all():
            raise ValueError("Invalid quantized file")
        p = path(arm)
        p.write_bytes(src[:start] + saved.tobytes() + src[start + saved.nbytes :])
        actual = rows(p)
        if not np.array_equal(actual[0], original[0]) or not np.array_equal(
            actual[1], saved
        ):
            raise ValueError("Bad reload")
        dw = ((actual[1] - original[1]) * scale / 2).T
        observed = parent.mux.signal(gate, up + x @ dw)
        if not np.allclose(
            observed - before, (features * (x @ dw)).sum(axis=1), atol=1e-8
        ):
            raise ValueError("Wrong delivery signal")
        doc["stats"][arm] = [
            float(np.max(abs(guard @ dw))),
            rms(after @ dw),
            rms(shifts[:, j]),
            rms(observed - before - shifts[:, j]),
            *(
                int(
                    sum(
                        pairs.oriented(qs[a]) * s[a] > 0 > pairs.oriented(qs[h]) * s[h]
                        for a, _, h in groups[k]
                    )
                )
                for k in pairs.KINDS
                for s in (before, observed)
            ),
        ]
        doc["files"][arm] = checksum(p)
        print("Verified cutoff edit", arm, doc["stats"][arm], flush=True)
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "cutoff-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--cutoff-fit"),
        (prev.READY, teacher.READY, parent.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
