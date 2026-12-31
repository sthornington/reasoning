"""Remove packed groups, then fit only existing Q3_K output block scales."""

import math
import random
import sys
from pathlib import Path

import dense_switch_exchange as pairs
import dense_switch_steps as steps
from binding_portable import checksum
from width_study import read

a, c, j, r = steps.a, steps.c, steps.j, steps.r
s = r.s
W = a.WIDTH
GROUPS = 33
BLOCK = 256
KEEP = 19
LAYERS = tuple(range(23))
SIZE = 110
HISTORY = steps.d.HALF
LAMBDA = 0.1
BOUND = 0.5
SEED = 7552009
SCRIPT = Path(__file__)
ROOT = s.ROOT / "scale-cut"
READY = ROOT / "selections.json"
TEST = ROOT / "held.json"
MODES = ("cut", "fit", "rotate")


def config():
    return {
        "script": checksum(SCRIPT),
        "pairing": checksum(pairs.SCRIPT),
        "original": r.deployment(c.BASE)[1],
        "question": read(r.marker(c.BASE))["digest"],
        "evidence": read(steps.capture().marker(c.BASE))["digest"],
        "limits": [r.N, HISTORY],
    }


def states(z, k, lo, hi):
    import numpy as np

    if not 0 <= lo < hi <= z.TOTAL:
        raise ValueError("Invalid state range")
    data = np.memmap(
        z.marker(c.BASE).with_suffix(".bin"),
        mode="r",
        dtype="<f4",
        shape=(z.TOTAL + len(z.REPEATS), c.trace.stride(c.W) // 4),
    )
    return data[lo:hi, k * 2 * W : (k * 2 + 1) * W].copy()


def samples(k, held):
    import numpy as np

    y = steps.capture()
    return (
        np.vstack((states(r, k, r.N, r.TOTAL), states(y, k, HISTORY, y.TOTAL)))
        if held
        else np.vstack((states(r, k, 0, r.N), states(y, k, 0, HISTORY)))
    )


def partitions(qs):
    import numpy as np

    n = len(qs)
    p = pairs.partners(qs)
    ix = np.array([k for k, q in enumerate(qs) if not q.side])
    step = np.arange(n, n + HISTORY, 8)
    first = np.r_[step, step + 1]
    return [
        (np.arange(n), None),
        (ix, np.array(p)[ix]),
        (np.arange(n, n + HISTORY), None),
        (first, first + 2),
    ]


def transform(data, part):
    i, j = part
    return data[:, i] if j is None else data[:, i] - data[:, j]


def energy(x):
    import numpy as np

    flat = x.ravel().astype(float)
    total = np.dot(flat, flat)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("No reference energy")
    return total


def gram(values, views):
    import numpy as np

    out = []
    for part in views:
        z = transform(values, part).reshape(len(values), -1)
        g = (z @ z.T).astype(float)
        out.append((g + g.T) / 2 / energy(z.sum(axis=0)))
    return np.mean(out, axis=0)


def select(mat, nkeep):
    import numpy as np

    n = len(mat)
    if (
        not 0 < nkeep < n
        or mat.shape != (n, n)
        or not np.isfinite(mat).all()
        or not np.allclose(mat, mat.T)
    ):
        raise ValueError("Not a loss matrix")
    drop = []
    available = set(range(n))
    while len(available) > nkeep:
        delta = 2 * mat[drop].sum(axis=0) + mat.diagonal()
        i = min(available, key=lambda k: (delta[k], k))
        drop.append(i)
        available.remove(i)
    swaps = 0
    while True:
        z = mat[drop].sum(axis=0)
        gain, i, k = min(
            (float(2 * (z[k] - z[i]) + mat[i, i] + mat[k, k] - 2 * mat[i, k]), i, k)
            for i in drop
            for k in available
        )
        if gain >= -1e-12:
            return sorted(available), swaps
        available.remove(k)
        available.add(i)
        drop.remove(i)
        drop.append(k)
        swaps += 1
        if swaps > 1000:
            raise ValueError("Selection failed to converge")


def contributions(gg, tab, adapter, k, x, eps):
    import numpy as np

    prefix = f"blk.{k}.ffn_"

    def matrix(name, n):
        t = tab[prefix + name + ".weight"]
        if t.tensor_type.name != "Q3_K":
            raise ValueError("Different quantization")
        return gg.dequantize(t.data.reshape(n, -1), t.tensor_type).astype(
            "f", copy=False
        )

    norm = tab[prefix + "norm.weight"].data.ravel()
    pre = x * (norm / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + eps))
    g = pre @ matrix("gate", GROUPS * BLOCK).T
    v = pre @ matrix("up", GROUPS * BLOCK).T
    hidden = g / (1 + np.exp(-np.clip(g, -80, 80))) * v
    h = hidden.reshape(len(x), GROUPS, BLOCK).transpose(1, 0, 2).copy()
    proj = matrix("down", W).reshape(W, GROUPS, BLOCK).transpose(1, 2, 0).copy()
    raw = h @ proj
    name = prefix + "down.weight"
    total = raw
    if name + a.A in adapter:
        left, right = adapter[name + a.A].astype("f"), adapter[name + a.B].astype("f")
        if left.shape != (4, GROUPS * BLOCK) or right.shape != (W, 4):
            raise ValueError("Unexpected rank")
        updates = h @ left.reshape(4, GROUPS, BLOCK).transpose(1, 2, 0)
        total = raw + (updates @ right.T) * 0.5
    if raw.shape != (GROUPS, len(x), W) or not np.isfinite(total).all():
        raise ValueError("Wrong contribution shape")
    return total, raw


def solve(raw, lost, views, whole):
    import numpy as np

    n, _, w = raw.shape
    mat = np.zeros((w, n, n))
    target = np.zeros((w, n))
    for part in views:
        basis = transform(raw, part).transpose(2, 1, 0).astype("f", order="C")
        residual = transform(lost[None], part)[0].T.copy()
        denom = energy(transform(whole[None], part))
        mat += (basis.transpose(0, 2, 1) @ basis) / denom
        target += np.einsum("wtn,wt->wn", basis, residual, optimize=True) / denom
    penalty = mat.trace(axis1=1, axis2=2) * LAMBDA / n
    mat[:, np.arange(n), np.arange(n)] += np.maximum(penalty, 1e-18)[:, None]
    return np.linalg.solve(mat, target[..., None])[..., 0].clip(-BOUND, BOUND)


def scale_data(t):
    if t.tensor_type.name != "Q3_K" or t.n_bytes != W * GROUPS * SIZE:
        raise ValueError("Unexpected down projection")
    return (
        t.data.reshape(W, GROUPS, SIZE)[:, :, 108:]
        .copy()
        .view("<f2")
        .reshape(W, GROUPS)
    )


def corrected(scale, delta):
    import numpy as np

    result = (scale.astype(float) * (1 + delta)).astype("<f2")
    if not np.isfinite(result).all() or np.any((scale == 0) & (result != 0)):
        raise ValueError("Scale overflow")
    return result


def effective(scale, after):
    import numpy as np

    return (
        np.divide(
            after.astype(float),
            scale.astype(float),
            out=np.ones(scale.shape),
            where=scale != 0,
        )
        - 1
    )


def rotate(k):
    return random.Random(SEED + k).randrange(1, W)


def changes(k, delta):
    import numpy as np

    return (np.zeros_like(delta), delta, np.roll(delta, rotate(k), axis=0))


def assess(total, raw, views, scale, k, keep, delta):
    import numpy as np

    drop = sorted(set(range(GROUPS)) - set(keep))
    full = total.sum(axis=0)
    lost = total[drop].sum(axis=0)
    kept = raw[keep]
    norms = [energy(transform(full[None], part)) for part in views]
    data = []
    for z in changes(k, delta):
        effect = effective(scale, corrected(scale, z))
        error = lost - np.einsum("gtw,wg->tw", kept, effect.astype("f"), optimize=True)
        data.append(
            [
                float(energy(transform(error[None], part)) / denom)
                for part, denom in zip(views, norms, strict=True)
            ]
        )
    return data


def marker(k):
    if k not in LAYERS:
        raise ValueError("Not a cut layer")
    return ROOT / f"layer-{k}.json"


def delta_path(k):
    return marker(k).with_suffix(".bin")


def validate(v):
    if len(v) != len(MODES) or any(
        len(z) != 4 or any(t < 0 or not math.isfinite(t) for t in z) for z in v
    ):
        raise ValueError("Invalid estimates")


def layer(k, cfg, file=None):
    doc = j.c.load(file or marker(k), {**cfg, "layer": k})
    keep = doc["keep"]
    path = delta_path(k)
    if (
        len(keep) != KEEP
        or sorted(set(keep)) != keep
        or not set(keep) <= set(range(GROUPS))
        or path.stat().st_size != W * KEEP * 8
        or checksum(path) != doc["hash"]
    ):
        raise ValueError("Changed kept groups or scale ratios")
    validate(doc["errors"])
    return doc


def get_delta(k):
    import numpy as np

    d = np.fromfile(delta_path(k), dtype="<f8").reshape(W, KEEP)
    if not np.isfinite(d).all() or np.any(np.abs(d) > BOUND):
        raise ValueError("Invalid fitted scale")
    return d


def checked(file=READY):
    cfg = config()
    data = j.c.load(file, cfg)
    if data != [layer(k, cfg) for k in LAYERS]:
        raise ValueError("Altered selection")
    return data


def test_config():
    return {**config(), "fit": read(READY)["digest"]}


def tested(file=TEST):
    doc = j.c.load(file, test_config())
    if len(doc) != len(LAYERS):
        raise ValueError("Missing test site")
    for info in doc:
        validate(info)
    return doc


def run(held):
    import numpy as np

    import bit_tensors

    dest = TEST if held else READY
    if dest.exists():
        return tested() if held else checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = test_config() if held else config()
    fitted = checked() if held else None
    views = partitions(s.study()[s.TEST if held else s.TRAIN])
    _, ref, files = r.deployment(c.BASE)
    r.t.a.verify(ref, files)
    r.checked(c.BASE, verify=True)
    steps.capture().checked(c.BASE, verify=True)
    gg = bit_tensors.library()
    reader = gg.GGUFReader(str(files[0]))
    ab = gg.GGUFReader(str(files[1]))
    if ab.fields["adapter.lora.alpha"].contents() != 2:
        raise ValueError("Unknown adapter scale")
    eps = float(reader.fields["mistral3.attention.layer_norm_rms_epsilon"].contents())
    tab = {t.name: t for t in reader.tensors}
    mats = {t.name: t.data for t in ab.tensors}
    rows = []
    for k in LAYERS:
        if not held and marker(k).exists():
            rows.append(layer(k, cfg))
            continue
        total, raw = contributions(gg, tab, mats, k, samples(k, held), eps)
        if held:
            keep = fitted[k]["keep"]
            delta = get_delta(k)
        else:
            keep, swaps = select(gram(total, views), KEEP)
            drop = sorted(set(range(GROUPS)) - set(keep))
            delta = solve(raw[keep], total[drop].sum(axis=0), views, total.sum(axis=0))
        scales = scale_data(tab[f"blk.{k}.ffn_down.weight"])[:, keep]
        result = assess(total, raw, views, scales, k, keep, delta)
        del total, raw
        if held:
            rows.append(result)
        else:
            tmp = delta_path(k).with_suffix(".tmp")
            tmp.write_bytes(delta.astype("<f8").tobytes())
            tmp.replace(delta_path(k))
            data = {
                "keep": keep,
                "swaps": swaps,
                "hash": checksum(delta_path(k)),
                "errors": result,
                "saturated": int(np.sum(np.abs(delta) >= BOUND)),
            }

            def verify(file, k=k):
                return layer(k, cfg, file)

            j.c.save(marker(k), {**cfg, "layer": k}, data, verify)
            rows.append(data)
        print(
            "Verified local errors",
            held,
            k,
            [round(float(np.mean(v)), 5) for v in result],
            flush=True,
        )
    r.t.a.verify(ref, files)
    j.c.save(dest, cfg, rows, tested if held else checked)


def job(held=False):
    from campaign import Work

    deps = (READY,) if held else (r.marker(c.BASE), steps.capture().marker(c.BASE))
    mode = "held" if held else "fit"
    return Work(
        "scale-" + mode,
        TEST if held else READY,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--scale-fit", mode),
        deps,
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] not in (["fit"], ["held"]):
            raise ValueError("Expected fit or held")
        run(sys.argv[1] == "held")
