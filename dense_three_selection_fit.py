"""Transfer a 120B name-by-quantity interaction into four existing value projections."""

import math
from pathlib import Path

import dense_three_name_teacher as teacher
import dense_three_preference_fit as prev
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = prev.ROOT / "transfer"
READY = ROOT / "fit.json"
parent, w, t = prev.parent, prev.w, prev.t
BASE, RESET, BOOST, QUIET = prev.BASE, prev.RESET, prev.BOOST, prev.QUIET
OUTPUT, CAUSE, SHAM = EDITS = ("contrast", "causal", "shuffled")
ORDER = (BASE, BOOST, QUIET, prev.REMOVE, *EDITS, RESET)
AMPLITUDE = 0.25


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(prev.SCRIPT),
        "teacher": read(teacher.READY)["digest"],
        "reference": read(prev.READY)["digest"],
        "inputs": prev.config(),
        "scale": AMPLITUDE,
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown interaction")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY):
    doc = t.j.c.load(file, config())
    orig = parent.path(BOOST).read_bytes()
    first = parent.writer.checked()["offsets"][1]
    end = first + 8 * w.W
    if (
        set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values())) != len(EDITS)
        or set(doc["stats"]) != set(EDITS)
    ):
        raise ValueError("Missing transfer comparison")
    for arm, sha in doc["files"].items():
        p = path(arm)
        blob = p.read_bytes()
        if (
            checksum(p) != sha
            or blob == orig
            or len(blob) != len(orig)
            or blob[:first] != orig[:first]
            or blob[end:] != orig[end:]
        ):
            raise ValueError("Unrelated bytes changed")
        m = doc["stats"][arm]
        if (
            len(m) != 8
            or not all(math.isfinite(v) and v >= 0 for v in m)
            or m[0] > 0.02
            or m[-1] > 2304
        ):
            raise ValueError("Invalid weight measurements")
    return doc


def deployment(arm):
    if arm not in EDITS:
        if arm not in ORDER:
            raise ValueError("Unknown comparison")
        return prev.deployment(arm)
    n, ref, files, v = prev.deployment(BOOST)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def transfer(qs, values):
    """Read the strength of the interaction. The teacher receives only the word code."""
    import numpy as np

    examples = teacher.questions()
    if set(values) != set(teacher.ARMS) or any(
        len(v) != len(examples) for v in values.values()
    ):
        raise ValueError("Missing teacher treatment")

    def key(q):
        return q.kind, q.world, q.limit, q.direction

    def role(q):
        return (1 - 2 * q.query) * (q.left - q.right)

    anchor = (np.array(values[teacher.BASE]) + np.array(values[teacher.RESET])) / 2
    natural = np.tanh(anchor / 2)
    outputs = np.column_stack(
        [
            natural,
            *(
                natural - np.tanh(np.array(values[arm]) / 2)
                for arm in (teacher.ROLE, teacher.SHAM)
            ),
        ]
    )
    if not np.isfinite(outputs).all():
        raise ValueError("Nonfinite teacher margin")
    bank = {}
    for i in range(0, len(examples), 8):
        group = examples[i : i + 8]
        coeff = np.array([role(q) for q in group])
        if len({key(q) for q in group}) != 1 or coeff @ coeff != 4:
            raise ValueError("Wrong calibration cube")
        bank[key(group[0])] = coeff @ outputs[i : i + 8] / 4
    if (
        len(bank) != len(examples) // 8
        or len(qs) != 3 * len(examples)
        or {q.uid for q in qs}
        != {(*q.uid[:-1], c) for q in examples for c in ("ab", "ba", "word")}
    ):
        raise ValueError("Unmatched presentation")
    return AMPLITUDE * np.array(
        [bank[key(q)] * role(q) * (-1 if q.code == "ba" else 1) for q in qs]
    )


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    prev.checked()
    _, ref, files, _ = prev.deployment(BOOST)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()

    def read_rows(p):
        vals = {v.name: v.data for v in gg.GGUFReader(str(p)).tensors}
        return np.stack([vals[k + w.A] for k in (w.G, w.U)]).astype(float)

    scale = math.sqrt(w.W) * next(
        v.data.reshape(-1).astype(float)
        for v in gg.GGUFReader(str(files[0])).tensors
        if v.name == w.N
    )
    initial = read_rows(files[1])
    base = read_rows(parent.deployment(BASE)[2][1])
    delta = ((initial - base) * scale / 2).reshape(8, w.W).T
    panels = {k: parent.load(rec, scale) for k, rec in parent.sources().items()}
    qs = [
        q
        for kind in teacher.data.cases.FAMILIES
        for q in teacher.data.questions()
        if q.kind == kind
    ]
    x, g, u = [
        np.vstack([panels[k][j] for k in teacher.data.cases.FAMILIES]) for j in range(3)
    ]
    gate, up = g + x @ delta[:, :4], u + x @ delta[:, 4:]
    guard, after = panels["guard"][0], panels["after"][0]
    b = prev.basis(guard, after)
    original = parent.mux.signal(gate, up)
    bias, select, _ = np.array(prev.replay.decomposition(qs, original)).T
    goals = transfer(qs, teacher.teacher().checked())
    targets = goals - (bias + select)[:, None]
    a = prev.features(gate)
    changes = prev.solve(x @ b, a, targets, np.ones(len(x)))
    src = files[1].read_bytes()
    start = parent.writer.checked()["offsets"][1]
    ROOT.mkdir(exist_ok=True, parents=True)

    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    doc = {"files": {}, "stats": {}}
    for j, (arm, change) in enumerate(zip(EDITS, changes, strict=True)):
        dw = b @ change
        if np.max(abs(guard @ dw)) > 1e-7:
            raise ValueError("Command drift")
        saved = (initial[1] + 2 * dw.T / scale).astype("<f2")
        if not np.isfinite(saved).all():
            raise ValueError("Projection overflow")
        p = path(arm)
        p.write_bytes(src[:start] + saved.tobytes() + src[start + saved.nbytes :])
        reloaded = read_rows(p)
        if not np.array_equal(saved, reloaded[1]) or not np.array_equal(
            initial[0], reloaded[0]
        ):
            raise ValueError("Unexpected stored transfer rows")
        actual = ((reloaded[1] - initial[1]) * scale / 2).T
        effect = (a * (x @ actual)).sum(1)
        signal = parent.mux.signal(gate, up + x @ actual)
        if not np.allclose(signal, original + effect, atol=1e-8):
            raise ValueError("Incorrect downstream effect")
        before, role, _ = np.array(prev.replay.decomposition(qs, signal)).T
        doc["stats"][arm] = [
            float(np.max(abs(guard @ actual))),
            rms(after @ actual),
            rms(goals[:, j]),
            rms(targets[:, j]),
            rms(effect - targets[:, j]),
            rms(before),
            rms(role - goals[:, j]),
            int(np.sum(signal * (original + targets[:, j]) > 0)),
        ]
        doc["files"][arm] = checksum(p)
        print("Verified 120B interaction transfer", arm, doc["stats"][arm], flush=True)
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "selection-transfer-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--selection-transfer-fit",
        ),
        (prev.READY, teacher.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
