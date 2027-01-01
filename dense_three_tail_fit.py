"""Repair the four gate/up channels using continuation states from training only."""

import math
from pathlib import Path

import dense_three_mux_fit as writer
import dense_three_tail_states as states
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
ROOT = states.ROOT / "projection"
READY = ROOT / "fit.json"
t, w, mux = writer.t, writer.w, writer.mux
BASE, RESET, ROUTE, WIDE = writer.BASE, writer.RESET, mux.ROUTE, mux.WIDE
QUIET, SHAM, BOOST, BALANCE = EDITS = ("quiet", "shuffle", "boost", "balance")
ORDER = (BASE, ROUTE, WIDE, *EDITS, RESET)
SEED, RANK, RIDGE = 82317, 4, 0.001


def sources():
    return {
        "guard": writer.guard.recorder(),
        "parcel": states.data.recorder("parcel"),
        "after": states.recorder(),
        "inventory": states.data.recorder("inventory"),
        "prior": writer.donor.capture,
    }


def config():
    return {
        "script": checksum(SCRIPT),
        "source": read(writer.READY)["digest"],
        "inputs": {k: read(v.READY)["digest"] for k, v in sources().items()},
        "rank": RANK,
        "ridge": RIDGE,
        "seed": SEED,
    }


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown repair")
    return ROOT / (arm + ".lora.gguf")


def checked(file=READY):
    doc = t.j.c.load(file, config())
    offsets = writer.checked()["offsets"]
    old = writer.parent.deployment(BASE)[2][1].read_bytes()
    if (
        set(doc["stats"]) != set(ORDER[:-1])
        or set(doc["files"]) != set(EDITS)
        or len(set(doc["files"].values())) != len(EDITS)
        or len(doc["modes"]) != 3
        or not all(0 <= v <= 1 for v in doc["modes"])
    ):
        raise ValueError("Invalid projection summary")
    for arm, m in doc["stats"].items():
        if (
            len(m) != 7
            or any(not math.isfinite(v) or v < 0 for v in m)
            or m[-1] > states.capture.N
            or m[2] > m[3]
        ):
            raise ValueError("Invalid training diagnostics")
        if arm in EDITS:
            data = path(arm).read_bytes()
            parts = [data[i : i + 8 * w.W] for i in offsets]
            if (
                checksum(path(arm)) != doc["files"][arm]
                or writer.replace(old, offsets, parts) != data
            ):
                raise ValueError("Unverified adapter change")
    return doc


def deployment(arm):
    if arm not in EDITS:
        if arm not in ORDER:
            raise ValueError("Unknown repair condition")
        return writer.deployment(arm)
    n, ref, files, tag = writer.parent.deployment(BASE)
    return n, {**ref, "adapter": checked()["files"][arm]}, (files[0], path(arm)), tag


def null_space(x):
    import numpy as np

    if len(x) >= x.shape[1]:
        raise ValueError("No free dimensions")
    q, r = np.linalg.qr(x.T, mode="complete")
    if np.min(abs(np.diag(r))) <= 1e-10:
        raise ValueError("Dependent protection constraints")
    return q[:, len(x) :]


def project(x, route, wide, tokens):
    """Fit the edits without token labels. Measure token alignment separately."""
    import numpy as np

    protected = np.vstack([x["guard"], x["parcel"]])
    basis = null_space(protected)
    after = x["after"]
    u, s, vt = np.linalg.svd(after @ basis, full_matrices=False)
    if len(s) <= RANK or s[RANK - 1] < 1e-9:
        raise ValueError("Insufficient continuation directions")
    top = u[:, :RANK]
    both = np.column_stack([route, wide])
    coeff = -vt[:RANK].T @ ((top.T @ (after @ both)) / s[:RANK, None])
    actual = basis @ coeff
    sham = basis @ np.random.default_rng(SEED).permutation(coeff[:, :8], axis=0)
    if (
        not np.allclose(protected @ np.column_stack([actual, sham]), 0, atol=1e-8)
        or not np.allclose(top.T @ (after @ (both + actual)), 0, atol=1e-8)
        or not np.isclose(np.linalg.norm(sham), np.linalg.norm(actual[:, :8]))
    ):
        raise ValueError("Projection or norm check failed")
    # A separate fit trades exact parcel preservation for smaller interference
    # with inventory and earlier reasoning data, retaining the command constraints.
    free = null_space(x["guard"])
    obs = np.vstack([x[k] for k in ("parcel", "after", "inventory", "prior")])
    y = -obs @ route
    y[: len(x["parcel"])] = 0
    h = obs @ free
    change = free @ np.linalg.solve(h.T @ h + RIDGE * np.eye(h.shape[1]), h.T @ y)
    if not np.allclose(x["guard"] @ change, 0, atol=1e-8):
        raise ValueError("Command constraint failure")
    edits = {
        QUIET: route + actual[:, :8],
        SHAM: route + sham,
        BOOST: wide + actual[:, 8:],
        BALANCE: route + change,
    }
    labels = (np.array(tokens)[:, None] == np.unique(tokens)[None, :]).astype(float)
    if labels.shape != top.shape:
        raise ValueError("Incorrect answer alphabet")
    labels /= np.linalg.norm(labels, axis=0)

    def overlap(values):
        return float(np.sum((top.T @ values) ** 2) / RANK)

    return edits, [
        float(np.sum(s[:RANK] ** 2) / np.sum(s**2)),
        overlap(labels),
        overlap(np.random.default_rng(SEED + 1).permutation(labels, axis=0)),
    ]


def load(rec, scale):
    import numpy as np

    matrix = (
        np.fromfile(rec.checked(), dtype="<f4", count=rec.N * (w.W + 12))
        .reshape(rec.N, -1)
        .astype(float)
    )
    x, u, g, a = np.split(matrix, [w.W, w.W + 4, w.W + 8], axis=1)
    if not np.allclose(
        np.linalg.norm(x / scale, axis=1), 1, atol=0.01
    ) or not np.allclose(g * np.exp(-np.logaddexp(0, -g)) * u, a, atol=2e-4, rtol=2e-4):
        raise ValueError("Invalid input coordinates")
    return x / scale, g, u


def diagnostics(panels, change, target):
    import numpy as np

    def signal(name, delta=None):
        x, g, u = panels[name]
        if delta is None:
            return mux.signal(g, u)
        shift = x @ delta
        return mux.signal(g + shift[:, :4], u + shift[:, 4:])

    def rms(a):
        return float(np.sqrt(np.mean(a**2)))

    drift = panels["guard"][0] @ change
    parcel = signal("parcel", change)
    reference = signal("parcel", target)
    return [
        float(np.linalg.norm(change - target)),
        rms(signal("after", change)),
        rms(drift),
        float(np.max(abs(drift))),
        rms(parcel - reference),
        rms(signal("inventory", change) - signal("inventory")),
        int(np.sum(parcel * reference > 0)),
    ]


def run():
    if READY.exists():
        return checked()
    import numpy as np

    import bit_tensors

    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    offsets = writer.checked()["offsets"]
    _, ref, files, _ = writer.parent.deployment(BASE)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    model = gg.GGUFReader(str(files[0]))
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float) for a in model.tensors if a.name == w.N
    )
    src = files[1].read_bytes()

    def rows(file):
        stored = {v.name: v.data for v in gg.GGUFReader(str(file)).tensors}
        return np.stack([stored[k + w.A] for k in (w.G, w.U)]).astype(float)

    old = rows(files[1])

    def delta(arr):
        return ((arr - old) * scale / 2).reshape(8, w.W).T

    route, wide = [delta(rows(writer.path(arm))) for arm in (ROUTE, WIDE)]
    panels = {k: load(rec, scale) for k, rec in sources().items()}
    edits, modes = project(
        {k: p[0] for k, p in panels.items()},
        route,
        wide,
        [seq[-1] for seq in states.inputs()],
    )
    doc = {"modes": modes, "files": {}, "stats": {}}
    stored = {BASE: route * 0, ROUTE: route, WIDE: wide}
    for arm, update in edits.items():
        new = (old + 2 * update.T.reshape(old.shape) / scale).astype("<f2")
        if not np.isfinite(new).all():
            raise ValueError("Nonfinite stored projection")
        path(arm).write_bytes(writer.replace(src, offsets, [p.tobytes() for p in new]))
        saved = rows(path(arm))
        if not np.array_equal(new, saved):
            raise ValueError("Reopened adapter changed")
        stored[arm] = delta(saved)
        doc["files"][arm] = checksum(path(arm))
    print("Calibration modes", modes, flush=True)
    for arm, update in stored.items():
        match = wide if arm in (WIDE, BOOST) else route
        doc["stats"][arm] = diagnostics(panels, update, match)
        print(arm, doc["stats"][arm], flush=True)
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "selector-tail-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--selector-tail-fit",
        ),
        (writer.READY, *(r.READY for r in sources().values())),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
