"""Distill deliberation through ordinary answers and paired gate interventions."""

import math
from pathlib import Path

import dense_three_budget_teacher as teacher
from binding_portable import checksum
from width_study import read

prior = teacher.stock.fit
parent, writer, prev, t, w = (
    prior.parent,
    prior.parent.writer,
    prior.prev,
    prior.t,
    prior.w,
)
SCRIPT = Path(__file__)
ROOT = teacher.ROOT / "edit"
READY = ROOT / "fit.json"
BASE, QUIET, RESET = prior.BASE, prior.QUIET, prior.RESET
SHORT, LONG, CROSS, SHAM = EDITS = ("rapid", "thought", "switch-gate", "fixed-goal")
ORDER = (BASE, QUIET, *EDITS, RESET)
SCALE = 0.25


def config():
    return {
        "driver": checksum(SCRIPT),
        "basis": checksum(prev.SCRIPT),
        "data": prev.config(),
        "parent": parent.checked()["files"][QUIET],
        "teacher": [
            read(teacher.marker(k))["digest"] for k in (teacher.SHORT, teacher.LONG)
        ],
        "scale": SCALE,
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown reasoning transfer")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY):
    doc = teacher.store.load(file, config())
    src = parent.path(QUIET).read_bytes()
    start = writer.checked()["offsets"][1]
    end = start + 8 * w.W
    if any(set(doc[k]) != set(EDITS) for k in ("stats", "files")):
        raise ValueError("Missing method")
    for arm, sha in doc["files"].items():
        raw = path(arm).read_bytes()
        if (
            checksum(path(arm)) != sha
            or len(raw) != len(src)
            or raw == src
            or raw[:start] != src[:start]
            or raw[end:] != src[end:]
        ):
            raise ValueError("Invalid four-row edit")
        m = doc["stats"][arm]
        if (
            len(m) != 7
            or any(not 0 <= v < math.inf for v in m)
            or m[0] > 0.02
            or any(type(v) != int or v > 2304 for v in m[-2:])
        ):
            raise ValueError("Invalid calibration measurements")
    return doc


def deployment(arm):
    if arm not in ORDER:
        raise ValueError("Unknown deployment")
    if arm not in EDITS:
        return prev.deployment(arm)
    n, ref, files, v = prev.deployment(QUIET)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def decisions(panel):
    questions = teacher.cases(panel)
    replies = teacher.checked(panel)["rows"]
    # A missing or nonconforming reply supplies no signed preference.
    return {
        q.uid: {"YES": 1, "NO": -1}.get(text.strip(), 0) if done else 0
        for q, (_, text, _, done, _) in zip(questions, replies, strict=True)
    }


def targets(qs, short, long):
    """Align both answer codes and both requests without consulting the key."""
    import numpy as np

    index = {q.uid: i for i, q in enumerate(qs)}
    expected = {(*key[:-1], code) for key in short for code in ("word", "ab", "ba")}
    if (
        set(short) != set(long)
        or set(index) != expected
        or len(index) != len(qs)
        or any(k[-1] != "word" for k in short)
    ):
        raise ValueError("Mismatched teacher and student inputs")
    other = np.array([index[q._replace(query=1 - q.query).uid] for q in qs])
    if np.any(other == np.arange(len(qs))) or not np.array_equal(
        other[other], np.arange(len(qs))
    ):
        raise ValueError("Expected opposite name")
    y = np.array(
        [
            [
                source[(*q.uid[:-1], "word")] * (-1 if q.code == "ba" else 1)
                for source in (short, long)
            ]
            for q in qs
        ]
    )
    if not np.isin(y, (-1, 0, 1)).all() or not np.any(y[:, 0]) or not np.any(y[:, 1]):
        raise ValueError("Empty or corrupt teacher preference")
    return SCALE * y, other


def learn(h, a, up, y, other):
    """Keep value inputs. Counterfactually supply the four gates from the paired name."""
    import numpy as np

    baseline = np.sum(a * up, axis=1)
    swapped = np.sum(a[other] * up, axis=1)
    residual = y - baseline[:, None]
    simple = prev.solve(h, a, residual, np.ones(len(h)))
    paired = prev.solve(
        np.vstack((h, h)),
        np.vstack((a, a[other])),
        np.vstack(
            (
                np.repeat(residual[:, 1:], 2, axis=1),
                np.column_stack((y[other, 1], y[:, 1])) - swapped[:, None],
            )
        ),
        np.full(2 * len(h), 0.5),
    )
    return dict(zip(EDITS, simple + paired, strict=True))


def coordinates():
    import numpy as np

    import bit_tensors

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
    panels = {
        k: parent.load(rec, scale)
        for k, rec in parent.sources().items()
        if k != "prior"
    }
    kinds = teacher.roles.data.cases.FAMILIES
    qs = [q for kind in kinds for q in teacher.roles.data.questions() if q.kind == kind]
    if len(qs) != 2304 or len({q.uid for q in qs}) != 2304:
        raise ValueError("Incomplete student matrix")
    x, g, u = [np.vstack([panels[k][j] for k in kinds]) for j in range(3)]
    a = prev.features(g + x @ delta[:, :4])
    up = u + x @ delta[:, 4:]
    guard, after = panels["guard"][0], panels["after"][0]
    return qs, x, a, up, guard, after, original, scale, rows


def run():
    if READY.is_file():
        return checked()
    import numpy as np

    cfg = config()
    qs, x, a, up, guard, after, original, scale, rows = coordinates()
    y, other = targets(qs, decisions(teacher.SHORT), decisions(teacher.LONG))
    basis = prev.basis(guard, after)
    changes = learn(x @ basis, a, up, y, other)
    src = parent.path(QUIET).read_bytes()
    start = writer.checked()["offsets"][1]
    ROOT.mkdir(parents=True, exist_ok=True)
    doc = {"files": {}, "stats": {}}

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    for arm, change in changes.items():
        dw = basis @ change
        if np.max(abs(guard @ dw)) > 1e-7:
            raise ValueError("Guard changed")
        saved = (original[1] + 2 * dw.T / scale).astype("<f2")
        if not np.isfinite(saved).all():
            raise ValueError("Invalid rounding")
        p = path(arm)
        p.write_bytes(src[:start] + saved.tobytes() + src[start + saved.nbytes :])
        current = rows(p)
        if not np.array_equal(current[0], original[0]) or not np.array_equal(
            current[1], saved
        ):
            raise ValueError("Bad reload")
        dw = ((current[1] - original[1]) * scale / 2).T
        actual = up + x @ dw
        ordinary = np.sum(a * actual, axis=1)
        swapped = np.sum(a[other] * actual, axis=1)
        doc["files"][arm] = checksum(p)
        doc["stats"][arm] = [
            float(np.max(abs(guard @ dw))),
            rms(after @ dw),
            rms(ordinary - y[:, 0]),
            rms(ordinary - y[:, 1]),
            rms(swapped - y[other, 1]),
            int(np.sum(ordinary * y[:, 1] > 0)),
            int(np.sum(swapped * y[other, 1] > 0)),
        ]
        print("Verified teacher fit", arm, doc["stats"][arm], flush=True)
    _, ref, files, _ = prev.deployment(QUIET)
    t.t.c.tr.r.t.a.verify(ref, files)
    teacher.store.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "reasoning-budget-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--budget-transfer"),
        (teacher.marker(teacher.LONG), parent.READY, prev.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
