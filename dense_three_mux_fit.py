"""Write and re-open four gates and four up projections in the compact adapter."""

import math
from pathlib import Path

import dense_three_donor_fit as donor
import dense_three_mux as mux
import dense_three_roles_data as data
from binding_portable import checksum
from width_study import read

parent, guard, w, t = donor.parent, donor.guard, donor.w, donor.t
SCRIPT = Path(__file__)
ROOT = data.ROOT.parent / "selector"
READY = ROOT / "fit.json"
KIND = "parcel"
BASE, RESET = parent.BASE, parent.RESET
EDITS = mux.EDITS
ORDER = (BASE, *EDITS, RESET)


def path(arm):
    if arm not in EDITS:
        raise ValueError("Unknown record treatment")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "fit": checksum(Path(mux.__file__)),
        "training": read(data.recorder(KIND).READY)["digest"],
        "inputs": read(data.READY)["digest"],
        "guard": read(guard.READY)["digest"],
        "original": parent.deployment(BASE)[1],
        "ridge": mux.RIDGE,
        "gain": mux.GAIN,
    }


def replace(src, offsets, parts):
    if len(offsets) != 2 or abs(offsets[0] - offsets[1]) < 8 * w.W:
        raise ValueError("Overlap between gate and up rows")
    out = bytearray(src)
    for start, part in zip(offsets, parts, strict=True):
        if len(part) != 8 * w.W or not 0 < start <= len(src) - len(part):
            raise ValueError("Wrong row extent")
        out[start : start + len(part)] = part
    return bytes(out)


def checked(file=READY):
    cfg = config()
    doc = t.j.c.load(file, cfg)
    old = parent.deployment(BASE)[2][1].read_bytes()
    offsets = doc["offsets"]
    if (
        offsets[1] != parent.checked()["offset"]
        or not 0 < doc["rank"] <= guard.N
        or any(set(doc[k]) != set(EDITS) for k in ("files", "stats", "cv"))
        or len(set(doc["files"].values()) | {cfg["original"]["adapter"]})
        != 1 + len(EDITS)
        or len(doc["probe"]) != 4
        or any(
            not 0 <= v <= n
            for v, n in zip(doc["probe"], (1152, 1152, 192, 192), strict=True)
        )
    ):
        raise ValueError("Incomplete selection fit")
    gates = set()
    for arm, sha in doc["files"].items():
        blob = path(arm).read_bytes()
        parts = [blob[i : i + 8 * w.W] for i in offsets]
        gates.add(parts[0])
        a, b = doc["cv"][arm]
        metrics = doc["stats"][arm]
        if (
            checksum(path(arm)) != sha
            or replace(old, offsets, parts) != blob
            or not 0 <= b <= 192
            or not b <= a <= 1152
            or len(metrics) != 6
            or not all(math.isfinite(v) and v >= 0 for v in metrics)
            or max(metrics[:2]) > 0.05
            or metrics[2] > metrics[3]
            or metrics[4] > metrics[5]
        ):
            raise ValueError("Unexpected stored intervention")
    if len(gates) != 1:
        raise ValueError("Control gates changed")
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

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    _, ref, files, _ = parent.deployment(BASE)
    t.t.c.tr.r.t.a.verify(ref, files)
    gg = bit_tensors.library()
    src = files[1].read_bytes()
    model = gg.GGUFReader(str(files[0]))
    scale = math.sqrt(w.W) * next(
        a.data.reshape(-1).astype(float) for a in model.tensors if a.name == w.N
    )
    adapter = gg.GGUFReader(str(files[1]))
    layers = {v.name: v for v in adapter.tensors}
    channels = list(
        t.b.VECTOR.unpack_from(parent.logic.fit.path(parent.logic.MODEL).read_bytes())[
            :4
        ]
    )
    if float(adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 2:
        raise ValueError("Unexpected scale")
    offsets, old = [], []
    for name in (w.G, w.U):
        dest = layers[name + w.B].data
        original = layers[name + w.A]
        if (
            not np.array_equal(dest[channels], np.eye(4))
            or np.count_nonzero(dest) != 4
            or original.data.shape != (4, w.W)
            or original.data.dtype != np.dtype("<f2")
        ):
            raise ValueError("Unexpected channel map")
        offsets.append(int(original.data_offset))
        old.append(original.data.astype(float))
    if replace(src, offsets, [v.astype("<f2").tobytes() for v in old]) != src:
        raise ValueError("Wrong adapter location")

    def load(file, n):
        matrix = (
            np.fromfile(file, dtype="<f4", count=n * (w.W + 12))
            .reshape(n, -1)
            .astype(float)
        )
        x, u, g, a = np.split(matrix, [w.W, w.W + 4, w.W + 8], axis=1)
        if not np.allclose(
            np.linalg.norm(x / scale, axis=1), 1, atol=0.01
        ) or not np.allclose(
            g * np.exp(-np.logaddexp(0, -g)) * u, a, atol=2e-4, rtol=2e-4
        ):
            raise ValueError("Inconsistent channel observations")
        return x, g, u

    data.inputs().checked()
    recorder = data.recorder(KIND)
    x, gate, up = load(recorder.checked(), recorder.N)
    protected = load(guard.recorder().checked(), guard.N)[0]
    qs = [data.questions()[i] for i in data.indices(KIND)]
    changes, doc = mux.train(qs, x / scale, gate, up, protected / scale)
    print("Calibration only", doc, flush=True)
    doc.update(offsets=offsets, stats={}, files={})
    for arm, (dg, du) in changes.items():
        new = (np.array(old) + 2 * np.array([dg, du]) / scale).astype("<f2")
        if not np.isfinite(new).all():
            raise ValueError("Projection overflow")
        path(arm).write_bytes(replace(src, offsets, [m.tobytes() for m in new]))
        stored = {v.name: v.data for v in gg.GGUFReader(str(path(arm))).tensors}
        saved = np.stack([stored[k + w.A] for k in (w.G, w.U)])
        if not np.array_equal(saved, new):
            raise ValueError("Reload failed")
        delta = (saved.astype(float) - old) / 2
        relative = []
        drift = []
        for want, actual in zip((dg, du), delta, strict=True):
            relative.append(
                float(
                    np.max(
                        np.linalg.norm(actual * scale - want, axis=1)
                        / np.linalg.norm(want, axis=1)
                    )
                )
            )
            v = protected @ actual.T
            drift.extend([float(np.sqrt(np.mean(v**2))), float(np.abs(v).max())])
        doc["stats"][arm] = relative + drift
        doc["files"][arm] = checksum(path(arm))
        print("Reopened", arm, doc["stats"][arm], flush=True)
    t.t.c.tr.r.t.a.verify(ref, files)
    t.j.c.save(READY, cfg, doc, checked)


def job():
    from campaign import Work

    return Work(
        "record-selector-fit",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--record-selector-fit",
        ),
        (data.recorder(KIND).READY, guard.READY, parent.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
