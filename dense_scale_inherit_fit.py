"""Transfer the arithmetic correction using nested channels and aligned activations."""

import math
import sys
from pathlib import Path

import dense_scale_inherit_capture as capture
import dense_scale_minimax_pack as pack
from binding_portable import checksum
from width_study import read

f, h, d, j, p = capture.f, capture.h, capture.d, capture.j, capture.p
b, w = f.b, f.w
SCRIPT = Path(__file__)
ROOT = capture.ROOT
READY = ROOT / "weights.json"
HELD = ROOT / "held.json"
BASE, RESET = capture.SMALL, "restore"
NONE, SLICE, BLANK, SHIFT, MATCH = "pad", "slice", "blank", "shift", "match"
ARMS = NONE, SLICE, BLANK, SHIFT, MATCH
TRAINED = BLANK, SHIFT, MATCH
LAYER = 22
EXPAND = j.d.previous.isolate(b)
EXPAND.RANK = 4


def files(m):
    base = d.tr.deployment(BASE)[2]
    if m in (BASE, RESET):
        return base
    if m not in ARMS:
        raise ValueError("Unknown student")
    return base[0], ROOT / (m + ".lora.gguf")


def deployment(m):
    if m in (BASE, RESET):
        return d.tr.deployment(BASE)
    return f.c.W, checked()["refs"][m], files(m)


def config():
    return {
        "driver": checksum(SCRIPT),
        "guide": read(f.old.READY)["digest"],
        "reader": checksum(f.SCRIPT),
        "base": d.tr.deployment(BASE)[1],
        "pack": checksum(pack.SCRIPT),
        "layout": read(pack.study.READY)["digest"],
        "writer": checksum(Path(b.a.__file__)),
        "rank": checksum(b.SCRIPT),
        "train": [
            read(capture.stage(part).marker(BASE))["digest"]
            for part in (p.TRAIN, capture.PROTECT)
        ],
        "original": read(p.marker(p.TRAIN))["digest"],
    }


def coordinates(selections):
    if any(not set(a["keep"][BASE]) <= set(a["keep"][d.SOURCE]) for a in selections):
        raise ValueError("Cuts must be nested")
    keep = selections[LAYER]["keep"]
    large, small = keep[d.SOURCE], keep[BASE]
    if (
        len(large) != 21
        or len(small) != 13
        or any(sorted(set(l)) != l for l in (large, small))
    ):
        raise ValueError("Changed group allocation")
    return [large.index(k) for k in small]


def subset(full, order):
    import numpy as np

    rows = np.asarray(full).reshape(21, pack.f.BLOCK, 4)
    if len(order) != 13 or len(set(order)) != 13 or not all(0 <= k < 21 for k in order):
        raise ValueError("Wrong submatrix")
    return rows[order].reshape(-1, 4)


def captured(part):
    import numpy as np

    z = capture.stage(part)
    z.checked(BASE, verify=True)
    width = h.width(BASE)
    raw = np.memmap(
        z.marker(BASE).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(z.N + len(z.DUP), z.stride(BASE) // 4),
    )
    x = raw[: z.N, : 4 * width].reshape(-1, 4, width).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid alignment")
    return x


def fit(x, locked, target, sliced, block):
    import numpy as np

    u, _ = f.solver.span(locked)

    def project(a):
        return a - u @ (u.T @ a)

    if (
        x.shape[1] != len(sliced)
        or target.shape != (len(x), 4)
        or len(sliced) != block * 13
    ):
        raise ValueError("Incorrect transfer shape")
    priors = {
        MATCH: project(sliced),
        BLANK: np.zeros_like(sliced),
        SHIFT: project(np.roll(sliced, 6 * block, axis=0)),
    }
    design = project(x.T).T
    gram = design @ design.T
    ridge = float(np.trace(gram) / (32 * len(gram)))
    if not ridge > 1e-10:
        raise ValueError("No transferable signal")
    result = {NONE: np.zeros_like(sliced), SLICE: sliced}
    errors = []
    for m, a in priors.items():
        error = target - x @ a
        step = project(
            design.T @ np.linalg.solve(gram + ridge * np.eye(len(gram)), error)
        )
        normal = design.T @ (design @ step - error) + ridge * step
        relative = float(np.linalg.norm(normal) / np.linalg.norm(design.T @ error))
        result[m] = a + step
        if not 0 <= relative < 1e-7 or np.max(np.abs(locked @ result[m])) > 1e-7:
            raise ValueError("Invalid protected transfer")
        errors.append(relative)
    return result, [u.shape[1], ridge, max(errors)]


def get(gg, path):
    reader = gg.GGUFReader(str(path))
    if reader.fields["adapter.lora.alpha"].contents() != b.a.ALPHA:
        raise ValueError("Unexpected gain")
    return {t.name: t.data for t in reader.tensors}


def saved(gg, base, m, right):
    import numpy as np

    mats = get(gg, files(m)[1])
    if mats.keys() != base.keys() or any(
        not np.array_equal(x, mats[name])
        for name, x in base.items()
        if name not in (b.A, b.B)
    ):
        raise ValueError("Unrelated tensors changed")
    left = mats[b.A]
    out = mats[b.B]
    if (
        left.shape != (8, h.width(BASE))
        or out.shape != (d.f.W, 8)
        or not np.array_equal(left[:4], base[b.A])
        or not np.array_equal(out[:, :4].astype(float) / 2, base[b.B])
        or not np.array_equal(out[:, 4:].T, right)
    ):
        raise ValueError("Changed existing rank or output axes")
    return left[4:].T.astype(float) * b.a.ALPHA / 8


def checked(file=READY, verify=False):
    doc = j.c.load(file, config())
    _, ref, _base = d.tr.deployment(BASE)
    extra = 4 * (h.width(BASE) + d.f.W)
    refs = doc["refs"]
    if set(refs) != set(ARMS) or len({r["adapter"] for r in refs.values()}) != len(
        ARMS
    ):
        raise ValueError("Missing edit or duplicate")
    for m, r in refs.items():
        if (
            r
            != {
                **ref,
                "parameters": ref["parameters"] + extra,
                "bytes": sum(x.stat().st_size for x in files(m)),
                "adapter": r["adapter"],
            }
            or r["bytes"] >= f.deployment(f.GUIDE)[1]["bytes"]
        ):
            raise ValueError("Deployment cost changed")
        if verify:
            d.tr.r.t.a.verify(r, files(m))
    if len({r["bytes"] for r in refs.values()}) != 1:
        raise ValueError("Unequal deployments")
    count, maximum = doc["rounding"]
    if not 0 <= count <= 4 * h.width(BASE) or not 0 <= maximum < 1e-7:
        raise ValueError("Unexpected Slice drift")
    for name in ("error", "locks"):
        if set(doc[name]) != set(ARMS) or not all(
            0 <= x < math.inf for x in doc[name].values()
        ):
            raise ValueError("Invalid metric")
    if (
        not math.isclose(doc["error"][NONE], 1)
        or doc["locks"][NONE]
        or any(doc["locks"][m] > 0.001 for m in TRAINED)
    ):
        raise ValueError("Failed preservation after export")
    return doc


def train():
    import numpy as np

    import bit_tensors

    if READY.exists():
        return checked(verify=True)
    cfg = config()
    _, ref, paths = d.tr.deployment(BASE)
    d.tr.r.t.a.verify(ref, paths)
    f.old.checked(verify=True)
    gg = bit_tensors.library()
    _, left, right = f.active(gg, f.GUIDE)
    order = coordinates(pack.masks())
    sliced = subset(left, order)
    X = captured(p.TRAIN)
    fixed = captured(capture.PROTECT)
    locked = np.vstack(
        (fixed.reshape(-1, len(sliced)), X[:, :-1].reshape(-1, len(sliced)))
    )
    Y = f.features(p.TRAIN)[:, -1] @ left
    result, info = fit(X[:, -1], locked, Y, sliced, pack.f.BLOCK)
    base = get(gg, paths[1])
    refs, errors, locks = {}, {}, {}
    for m in ARMS:
        mats = EXPAND.expand(base, result[m], right)
        path = files(m)[1]
        b.a.write(gg, path, mats)
        actual = saved(gg, base, m, right)
        expected = (result[m] * 4).astype("<f2").astype(float) / 4
        if not np.array_equal(expected, actual):
            raise ValueError("Different stored correction")
        if m == SLICE:
            rounding = [
                int(np.count_nonzero(sliced != actual)),
                float(np.max(np.abs(sliced - actual))),
            ]
        errors[m] = f.old.ratio((X[:, -1] @ actual - Y) @ right, Y @ right)
        locks[m] = f.old.ratio((locked @ actual) @ right, Y @ right)
        extra = sum(x.size for x in mats.values()) - sum(x.size for x in base.values())
        refs[m] = {
            **ref,
            "adapter": checksum(path),
            "parameters": ref["parameters"] + extra,
            "bytes": sum(x.stat().st_size for x in files(m)),
        }
        print(
            "Verified smaller file",
            m,
            refs[m]["bytes"],
            errors[m],
            locks[m],
            flush=True,
        )
    doc = {
        "refs": refs,
        "error": errors,
        "locks": locks,
        "solve": info,
        "rounding": rounding,
    }
    j.c.save(READY, cfg, doc, lambda path: checked(path, True))


def held_config():
    return {
        "driver": checksum(SCRIPT),
        "model": read(READY)["digest"],
        "test": read(capture.stage(p.TEST).marker(BASE))["digest"],
        "target": read(p.marker(p.TEST))["digest"],
    }


def tested(file=HELD):
    stats = j.c.load(file, held_config())
    if set(stats) != {*w.PANELS, "all"}:
        raise ValueError("Missing comparison panel")
    for values in stats.values():
        if (
            set(values) != set(ARMS)
            or not math.isclose(values[NONE], 1)
            or not all(0 <= x < math.inf for x in values.values())
        ):
            raise ValueError("Invalid held comparison")
    return stats


def evaluate():
    import numpy as np

    import bit_tensors

    if HELD.exists():
        return tested()
    checked(verify=True)
    f.old.checked(verify=True)
    gg = bit_tensors.library()
    _, left, right = f.active(gg, f.GUIDE)
    target = (f.features(p.TEST)[:, -1] @ left) @ right
    x = captured(p.TEST)[:, -1]
    base = get(gg, files(BASE)[1])
    values = {m: (x @ saved(gg, base, m, right)) @ right for m in ARMS}
    indices = np.array([i // w.N for i, *_ in f.v.sample(p.TEST)])
    scores = {}
    for i, name in enumerate((*w.PANELS, "all")):
        mask = indices == i if name != "all" else np.ones(len(indices), dtype=bool)
        scores[name] = {
            m: f.old.ratio(v[mask] - target[mask], target[mask])
            for m, v in values.items()
        }
    j.c.save(HELD, held_config(), scores, tested)
    print("Held proposal errors", scores, flush=True)


def jobs():
    from campaign import Work

    args = ("flock", ".local/budget-gram.lock", "./run-block-cut", "--inherit-weights")
    yield Work(
        "inherit-weights-fit",
        READY,
        (*args, "fit"),
        (
            capture.stage(capture.PROTECT).marker(BASE),
            capture.stage(p.TRAIN).marker(BASE),
            f.old.READY,
        ),
    )
    yield Work(
        "inherit-weights-test",
        HELD,
        (*args, "test"),
        (READY, capture.stage(p.TEST).marker(BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"fit": train, "test": evaluate}[sys.argv[1]]()
