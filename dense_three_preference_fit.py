"""Fold the first-step name correction into four existing value rows, with frozen gates."""

import math
from pathlib import Path

import dense_three_name_effect as replay
import dense_three_tail_fit as parent
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = parent.ROOT / "preference"
READY = ROOT / "fit.json"
w, t = parent.w, parent.t
BASE, RESET, BOOST, QUIET = parent.BASE, parent.RESET, parent.BOOST, parent.QUIET
REMOVE, STRONG, ROLE, SHAM = EDITS = ("remove", "emphasis", "selection", "rotated")
ORDER = (BASE, BOOST, QUIET, *EDITS, RESET)
RIDGE = 0.01


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown transfer")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "script": checksum(SCRIPT),
        "projection": checksum(replay.SCRIPT),
        "parent": read(parent.READY)["digest"],
        "source": parent.checked()["files"][BOOST],
        "inputs": {k: read(s.READY)["digest"] for k, s in parent.sources().items()},
        "ridge": RIDGE,
    }


def checked(file=READY):
    doc = t.j.c.load(file, config())
    start = parent.writer.checked()["offsets"][1]
    old = parent.path(BOOST).read_bytes()
    end = start + 8 * w.W
    if (
        set(doc["files"]) != set(EDITS)
        or set(doc["stats"]) != set(EDITS)
        or len(set(doc["files"].values())) != len(EDITS)
    ):
        raise ValueError("Incomplete comparison")
    for arm, sha in doc["files"].items():
        raw = path(arm).read_bytes()
        if (
            checksum(path(arm)) != sha
            or raw == old
            or len(old) != len(raw)
            or raw[:start] != old[:start]
            or raw[end:] != old[end:]
        ):
            raise ValueError("Unexpected change outside the four value rows")
        vals = doc["stats"][arm]
        if (
            len(vals) != 10
            or not all(math.isfinite(v) and v >= 0 for v in vals)
            or vals[1] > 0.02
            or vals[5] > 1
            or vals[-1] > 2304
        ):
            raise ValueError("Invalid reconstruction measurement")
    return doc


def deployment(arm):
    if arm not in EDITS:
        if arm not in ORDER:
            raise ValueError("Unexpected comparison")
        return parent.deployment(arm)
    n, ref, files, v = parent.deployment(BOOST)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), v


def basis(guard, after):
    """Suppress command drift and the leading four continuation modes."""
    import numpy as np

    b = parent.null_space(guard)
    _, s, v = np.linalg.svd(after @ b, full_matrices=False)
    if min(s[:4]) <= 1e-8 or len(s) < 5:
        raise ValueError("Cannot protect continuation modes")
    return b @ (np.linalg.qr(v[:4].T, mode="complete")[0][:, 4:])


def features(gate):
    import numpy as np

    return gate * np.exp(-np.logaddexp(0, -gate)) * parent.mux.SIGNS


def solve(h, a, targets, weights):
    """Solve in the exact linear coordinates of the frozen gated product."""
    import numpy as np

    if (
        a.shape != (len(h), 4)
        or targets.shape[0] != len(h)
        or weights.shape != (len(h),)
        or np.min(weights) <= 0
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Invalid linearized correction")
    gram = (h @ h.T) * (a @ a.T)
    ridge = RIDGE * np.trace(gram) / len(h)
    if not ridge > 0:
        raise ValueError("Empty activation coordinates")
    gram.flat[:: len(gram) + 1] += ridge / weights
    y = np.linalg.solve(gram, targets)
    return [h.T @ (a * column[:, None]) for column in y.T]


def learn(qs, x, gate, up, guard, after):
    import numpy as np

    b = basis(guard, after)
    h = x @ b
    a = features(gate)
    scores = parent.mux.signal(gate, up)
    terms = np.array(replay.decomposition(qs, scores))
    # The reconstruction uses only input conditions and actual student activations.
    targets = -terms[:, [0, 1, 2]]
    unit = np.ones(len(x))
    simple = solve(h, a, targets, unit)
    # Give each example with different levels at the middle cutoff fivefold weight.
    focus = np.array([5.0 if q.limit == 1 and q.left != q.right else 1.0 for q in qs])
    emphasis = solve(h, a, targets[:, :1], focus)[0]
    return (
        {
            arm: b @ change
            for arm, change in zip(
                EDITS, (simple[0], emphasis, simple[1], simple[2]), strict=True
            )
        },
        scores,
        terms,
    )


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    cfg = config()
    _, ref, files, _ = parent.deployment(BOOST)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float)
        for a in gg.GGUFReader(str(files[0])).tensors
        if a.name == w.N
    )

    def rows(p):
        bank = {v.name: v.data for v in gg.GGUFReader(str(p)).tensors}
        return np.stack([bank[k + w.A] for k in (w.G, w.U)]).astype(float)

    old = rows(files[1])
    vanilla = rows(parent.deployment(BASE)[2][1])
    delta = ((old - vanilla) * scale / 2).reshape(8, w.W).T
    panels = {k: parent.load(rec, scale) for k, rec in parent.sources().items()}
    data = parent.states.data
    qs = [q for kind in data.cases.FAMILIES for q in data.questions() if q.kind == kind]
    x, g, u = [np.vstack([panels[k][j] for k in data.cases.FAMILIES]) for j in range(3)]
    gate = g + x @ delta[:, :4]
    up = u + x @ delta[:, 4:]
    guard = panels["guard"][0]
    after = panels["after"][0]
    edits, scores, terms = learn(qs, x, gate, up, guard, after)
    src = files[1].read_bytes()
    start = parent.writer.checked()["offsets"][1]
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = {"files": {}, "stats": {}}

    def rms(v):
        return float(np.sqrt(np.mean(v**2)))

    for arm, change in edits.items():
        if np.max(abs(guard @ change)) > 1e-7:
            raise ValueError("Guard leakage")
        new = (old[1] + 2 * change.T / scale).astype("<f2")
        buf = new.tobytes()
        if not np.isfinite(new).all():
            raise ValueError("Invalid quantized edit")
        path(arm).write_bytes(src[:start] + buf + src[start + len(buf) :])
        saved = rows(path(arm))
        if not np.array_equal(saved[0], old[0]) or not np.array_equal(saved[1], new):
            raise ValueError("Changed stored projection")
        actual = ((saved[1] - old[1]) * scale / 2).T
        result = parent.mux.signal(gate, up + x @ actual)
        expected = scores - terms[:, {ROLE: 1, SHAM: 2}.get(arm, 0)]
        remaining = np.array(replay.decomposition(qs, result))
        relative = float(np.linalg.norm(actual - change) / np.linalg.norm(change))
        if not np.allclose(
            result - scores, (features(gate) * (x @ actual)).sum(axis=1), atol=1e-8
        ):
            raise ValueError("Gated projection did not reconstruct")
        doc["stats"][arm] = [
            float(np.linalg.norm(actual)),
            float(np.max(abs(guard @ actual))),
            rms(after @ actual),
            rms(result - expected),
            rms(scores - expected),
            relative,
            rms(terms[:, 0]),
            rms(remaining[:, 0]),
            rms(remaining[:, 1] - terms[:, 1]),
            int(np.sum(result * expected > 0)),
        ]
        doc["files"][arm] = checksum(path(arm))
        print("Verified four value rows", arm, doc["stats"][arm], flush=True)
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "name-value-fit",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--name-value-fit"),
        (parent.READY, replay.marker(replay.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
