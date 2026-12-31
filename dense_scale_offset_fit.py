"""Inhibit an existing decision product with a common offset in its two SiLU gates."""

import math
from pathlib import Path

import dense_scale_offset_trace as g
from binding_portable import checksum
from width_study import read

t, j, c, d = g.t, g.j, g.c, g.d
f, a = d.f, d.a
ROOT = g.ROOT / "deploy"
READY = ROOT / "offsets.json"
SCRIPT = Path(__file__)
CONTROL = "wide-origin"
TREATMENTS = ("post", "context", "opposite")
PAIRS = {size + "-" + tag: (size, tag) for size in g.WIDTHS for tag in TREATMENTS}
ARMS = (CONTROL, *PAIRS)
MARGIN = 12.0
MEASURE = ("norm", "drift", "post", "history", "prefix")


def baseline(size):
    if size not in g.WIDTHS:
        raise ValueError("Unknown source")
    return d.deployment("own") if size == g.SMALL else d.t.d.original("pair")


def config():
    return {
        "code": checksum(SCRIPT),
        "trace": checksum(g.SCRIPT),
        "original": checksum(d.SCRIPT),
        "base": [baseline(size)[1] for size in g.WIDTHS],
        "targets": [read(item.marker)["digest"] for item in g.jobs()],
        "margin": MARGIN,
    }


def files(m):
    if m == CONTROL:
        return baseline(g.WIDE)[2]
    return baseline(PAIRS[m][0])[2][0], ROOT / (m + ".gguf")


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    if (
        doc["refs"].get(CONTROL) != baseline(g.WIDE)[1]
        or set(doc["refs"]) != set(ARMS)
        or set(doc["metrics"]) != set(PAIRS)
    ):
        raise ValueError("Missing gated file")
    if (
        len(
            {r["adapter"] for r in doc["refs"].values()}
            | {baseline(g.SMALL)[1]["adapter"]}
        )
        != len(ARMS) + 1
    ):
        raise ValueError("Duplicate treatment")
    hashes = {}
    for m, (size, tag) in PAIRS.items():
        ref = doc["refs"][m]
        expected = baseline(size)[1]
        if any(ref[k] != expected[k] for k in ("model", "parameters", "bytes")) or ref[
            "bytes"
        ] != sum(v.stat().st_size for v in files(m)):
            raise ValueError("Physical cost changed")
        if verify:
            for key, path in zip(("model", "adapter"), files(m), strict=True):
                if path not in hashes:
                    hashes[path] = checksum(path)
                if hashes[path] != ref[key]:
                    raise ValueError("Changed physical export")
        vals = doc["metrics"][m]
        if (
            len(vals) != len(MEASURE)
            or not all(math.isfinite(z) and z >= 0 for z in vals)
            or vals[0] == 0
            or vals[1] > 0.1
            or any(x > 1 for x in vals[2:])
        ):
            raise ValueError("Calibration failed")
        if (tag == "context" and min(vals[2:]) < 1) or (tag == "post" and vals[2] != 1):
            raise ValueError("Gate remained open")
    return doc


def deployment(m):
    if m in (c.BASE, c.RESET):
        return d.deployment(m)
    return c.W, checked()["refs"][m], files(m)


def direction(openings, negative, gate):
    """Successively project the offset onto the most violated normalized constraint."""
    import numpy as np

    if (
        openings.ndim != 2
        or not len(openings)
        or negative.ndim != 2
        or not len(negative)
        or gate.shape != (len(negative), 2)
    ):
        raise ValueError("Missing inputs")
    if any(not np.isfinite(x).all() for x in (openings, negative, gate)):
        raise ValueError("Nonfinite calibration")
    basis, singular, _ = np.linalg.svd(openings.T, full_matrices=False)
    basis = basis[:, singular > singular[0] * 1e-12]
    rows = negative - (negative @ basis) @ basis.T
    norm = np.linalg.norm(rows, axis=1)
    if (norm < 1e-8).any():
        raise ValueError("Guard lies inside protected span")
    rows /= norm[:, None]
    gram = rows @ rows.T
    need = (MARGIN + gate.max(axis=1)) / norm
    alpha = np.zeros_like(need)
    for _ in range(100000):
        i = int(need.argmax())
        if need[i] <= 1e-7:
            break
        step = need[i]
        alpha[i] += step
        need -= step * gram[i]
    else:
        raise ValueError("Offset did not converge")
    w = rows.T @ alpha
    if (
        np.max(np.abs(openings @ w)) > 1e-6
        or (gate - negative @ w[:, None]).max() > -MARGIN + 1e-5
    ):
        raise ValueError("Violation of protected response")
    return w


def calibration(size):
    import numpy as np

    stage = g.stage(size)
    for m in g.ORDER:
        stage.checked(m, verify=True)
    pos = g.after.impact.states
    data = pos(stage, c.BASE, d.K)
    old = g.a.stage() if size == g.SMALL else t.r
    n = 3 * g.N if size == g.SMALL else g.N
    if not np.array_equal(data[:n], pos(old, c.BASE, d.K)[:n]):
        raise ValueError("Changed training activations")
    return d.l.normalize(data)


def weights(gg, paths):
    src = gg.GGUFReader(str(paths[1]))
    if src.fields["adapter.lora.alpha"].contents() != a.ALPHA:
        raise ValueError("Changed scaling")
    return {q.name: q.data for q in src.tensors}


def write(old, delta):
    import numpy as np

    name = a.GATE + d.LO
    export = dict(old)
    export[name] = (old[name].astype(float) - delta[None, :]).astype("<f2")
    if not np.isfinite(export[name]).all():
        raise ValueError("Nonfinite gate")
    return export


def export(gg, size, rows, refs, metrics):
    import numpy as np

    n = g.N
    _, ref, paths = baseline(size)
    _, source, plain = g.source(size)
    for info, pair in [(ref, paths), (source, plain)]:
        t.r.t.a.verify(info, pair)
    old = weights(gg, paths)
    pair = d.a.checked()["pair"]
    _, base, scale, _, _ = d.material(gg, plain, pair)
    x = rows * scale
    for k in (a.GATE, a.UP):
        if (
            not np.array_equal(old[k + d.HI][pair], np.eye(2))
            or np.count_nonzero(old[k + d.HI]) != 2
        ):
            raise ValueError("Unexpected input factors")
    up = x[:n] @ (base[1] + old[a.UP + d.LO].astype(float)).T
    down = (
        base[2]
        + old[a.DOWN + d.HI][:, 4:6].astype(float)
        @ old[a.DOWN + d.LO][4:6, pair].astype(float)
        / 4
    )

    def gates(mats):
        return x @ (base[0] + mats[a.GATE + d.LO].astype(float)).T

    def signal(gate):
        h = gate[:n]
        return (h / (1 + np.exp(-np.clip(h, -100, 100))) * up) @ down.T

    initial = gates(old)
    original = signal(initial)
    level = np.median(np.linalg.norm(original, axis=1))
    if not level > 0:
        raise ValueError("No opening contrast")
    offsets = {
        tag: direction(rows[:n], rows[n:stop], initial[n:stop])
        for tag, stop in (("post", 3 * n), ("context", len(rows)))
    }
    offsets["opposite"] = -offsets["context"]
    for tag, offset in offsets.items():
        m = size + "-" + tag
        out = files(m)
        updated = write(old, offset / scale)
        a.write(gg, out[1], updated)
        saved = weights(gg, out)
        if set(saved) != set(old) or any(
            saved[k].tobytes() != old[k].tobytes() for k in old if k != a.GATE + d.LO
        ):
            raise ValueError("Unrelated tensor changed")
        actual = gates(saved)
        drift = float(np.linalg.norm(signal(actual) - original, axis=1).max() / level)
        quiet = actual.max(axis=1) <= -11
        end = len(rows) - g.PARTIAL
        checks = [
            float(np.mean(group))
            for group in (quiet[n : 3 * n], quiet[3 * n : end], quiet[end:])
        ]
        metrics[m] = [float(np.linalg.norm(offset)), drift, *checks]
        refs[m] = {**ref, "adapter": checksum(out[1])}
        print("Audited offset", m, metrics[m], flush=True)
    t.r.t.a.verify(ref, paths)


def run():
    import bit_tensors

    if READY.is_file():
        return checked(verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    gg = bit_tensors.library()
    refs = {CONTROL: baseline(g.WIDE)[1]}
    metrics = {}
    for size in g.WIDTHS:
        export(gg, size, calibration(size), refs, metrics)
    j.c.save(
        READY, cfg, {"metrics": metrics, "refs": refs}, lambda path: checked(path, True)
    )


def job():
    from campaign import Work

    return Work(
        "offset-export",
        READY,
        ("flock", ".local/budget-gram.lock", "./run-block-cut", "--offset-fit"),
        tuple(obj.marker for obj in g.jobs()),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
