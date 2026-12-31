"""Transfer a bounded final-normalization edit across frozen residual projections."""

import hashlib
import math
import sys
from pathlib import Path

import dense_stream_blend_trial as t
import dense_stream_table as tab
from binding_portable import checksum
from width_study import read

ROOT = t.b.ROOT / "gain"
SOURCE = t.b.DRIFT
FILES = (SOURCE, t.b.PAIR, t.b.PERM)
ARMS = ("raw", "protected", "permuted")
BASE = "unchanged"
WIDTH = t.p.WIDTH
FACT = tab.ACTIONS["FACT"]


def marker(a):
    if a not in FILES:
        raise ValueError("Unknown projection")
    return ROOT / (a + ".json")


def model(a, mode):
    if mode not in ARMS:
        raise ValueError("Unknown gain")
    return marker(a).with_name(a + "-" + mode + ".gguf")


def config(a):
    pack = t.pack.checked(a)
    return {
        "source": checksum(Path(__file__)),
        "table": checksum(Path(tab.__file__)),
        "input": read(t.tap(a))["digest"],
        "projection": a,
        "model": pack["model"],
        "adapter": pack["adapter"],
        "frozen": read(marker(SOURCE))["digest"] if a != SOURCE else None,
    }


def shared():
    import numpy as np

    if WIDTH != 2816 or t.b.LEFT != 4 or t.b.CUT != 256:
        raise ValueError("Unexpected projection")
    return np.r_[0:1024, 1280:WIDTH]


def pairs(n):
    import numpy as np

    start = np.arange(0, n, 8)
    if n % 8:
        raise ValueError("Incomplete history")
    return np.r_[start + 2, start + 5], np.r_[start, start + 4]


def direction(x, heads):

    left, right = pairs(len(x))
    margin = heads[2] - heads[[0, 1, 3]].mean(0)
    return (x[left] - x[right]).mean(0) * margin


def constraints(x, heads, winners):
    import numpy as np

    if (
        len(x) != 512
        or winners.shape != x[:384].shape
        or heads.shape != (4, x.shape[1])
    ):
        raise ValueError("Use only the fitting rows")
    reason, tools = x[:384], x[384:]
    left, right = pairs(len(tools))
    other = np.setdiff1d(np.arange(len(tools)), np.r_[left, right])
    f = tools * heads[2]
    return np.vstack(
        [
            reason * heads[2],
            reason * winners,
            *(tools * heads[i] for i in (0, 1, 3)),
            f[other],
            (f[left] + f[right]) / 2,
        ]
    )


def fit(d, nuisance):
    import numpy as np

    _, s, v = np.linalg.svd(nuisance, full_matrices=False)
    v = v[s > s.max() * 1e-12]

    def remove(z):
        return z - v.T @ (v @ z)

    directions = np.vstack((d, remove(d), remove(np.roll(d, 977))))
    den = np.linalg.norm(directions, axis=1)
    if not np.isfinite(den).all() or den.min() <= 1e-12 * max(1, den.max()):
        raise ValueError("No surviving direction")
    units = directions / den[:, None]
    edits = units * min(4.0 / (units[1] @ d), 0.5 / np.abs(units).max())
    if np.abs(nuisance @ edits[1:].T).max() > 1e-7:
        raise ValueError("Protection failed")
    return edits, len(v)


def gain(gg, path):
    import numpy as np

    tensor = next(
        v for v in gg.GGUFReader(str(path)).tensors if v.name == "output_norm.weight"
    )
    g = tensor.data.reshape(-1).copy()
    if (
        g.dtype != "<f4"
        or g.shape != (WIDTH,)
        or not np.isfinite(g).all()
        or (g == 0).any()
    ):
        raise ValueError("Invalid norm")
    return g, int(tensor.data_offset)


def export(src, dest, offset, old, new):
    # Hash the complete file twice, once with the original norm spliced back in.
    if old == new or len(new) != len(old) or offset < 0:
        raise ValueError("Invalid edit")
    tmp = dest.with_suffix(".partial")
    if tmp.resolve() in (src.resolve(), dest.resolve()) or tmp.is_symlink():
        raise ValueError("Bad scratch path")
    with src.open("rb") as f, tmp.open("wb") as out:
        out.write(f.read(offset))
        if f.read(len(old)) != old:
            raise ValueError("Changed normalization offset")
        out.write(new)
        for block in iter(lambda: f.read(2**20), b""):
            out.write(block)
    original, edited = hashlib.sha256(), hashlib.sha256()
    with tmp.open("rb") as f:
        prefix = f.read(offset)
        if f.read(len(new)) != new:
            raise ValueError("Wrong saved normalization")
        for h, data in ((original, old), (edited, new)):
            h.update(prefix)
            h.update(data)
        for block in iter(lambda: f.read(2**20), b""):
            original.update(block)
            edited.update(block)
    if original.hexdigest() != checksum(src):
        raise ValueError("Edit outside selected range")
    tmp.replace(dest)
    return edited.hexdigest()


def scores(raw, y):
    ref = raw[BASE]
    if len(y) != 64 or len(ref) != 256:
        raise ValueError("Incomplete check")
    starts = range(0, 64, 8)
    target = [(i + j, i + k) for i in starts for j, k in ((2, 0), (5, 4))]
    if any(y[l] != FACT or y[r] == FACT for l, r in target):
        raise ValueError("Ambiguous card labels")
    out = {}
    for mode, z in raw.items():
        flips = tab.stats(ref, z, y)
        both = sum(z[192 + i] == y[i] and z[192 + j] == y[j] for i, j in target)
        out[mode] = [sum(flips[:3]), *flips[3:-1], both]
    return out


def passes(summary):
    b, r, p, u = (summary[k] for k in (BASE, *ARMS))
    return p[-1] > max(b[-1], u[-1]) and p[3] == 0 and p[0] <= r[0]


def checked(a, file=None, verify=False):
    data = t.c.load(file or marker(a), config(a))
    tab.validate(data["winners"], 256, [BASE, *ARMS, "native"])
    if data["scores"] != scores(data["winners"], tab.labels()[1]):
        raise ValueError("Changed decisions")
    if set(data["files"]) != set(ARMS) or len(data["base"]) != 64:
        raise ValueError("Missing deployment")
    for mode in ARMS:
        path = model(a, mode)
        delta = data["edits"][mode]
        if len(delta) != 2560 or not all(abs(v) <= 0.5000001 for v in delta):
            raise ValueError("Unbounded change")
        if path.stat().st_size != t.paths(a)[0].stat().st_size or (
            verify and checksum(path) != data["files"][mode]
        ):
            raise ValueError("Changed edited GGUF")
        if not all(math.isfinite(v) for v in data["effects"][mode]):
            raise ValueError("Invalid change")
    if a != SOURCE:
        origin = checked(SOURCE)
        if any(data[k] != origin[k] for k in ("base", "rank", "edits")):
            raise ValueError("Refit or mismatched readout")
    return data


def run(a):
    import numpy as np

    import bit_tensors

    if marker(a).exists():
        return checked(a, verify=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    t.verify(a)
    t.recorder().checked(t.CONTROL, a)
    cfg = config(a)
    src, _ = t.paths(a)
    gg = bit_tensors.library()
    g, offset = gain(gg, src)
    keep = shared()
    v = tab.matrix(gg, src, WIDTH)

    def decode(ids):
        codes = v.data.reshape(tab.VOCAB, -1)[ids]
        return gg.dequantize(codes, v.tensor_type).astype(float)[:, keep]

    if list(tab.ACTIONS) != ["YES", "NO", "FACT", "WEB"]:
        raise ValueError("Changed controls")
    heads = decode(list(tab.ACTIONS.values()))
    base = hashlib.sha256(g[keep].tobytes() + heads.tobytes()).hexdigest()
    x, z = tab.final(t.tap(a).with_suffix(".bin"), 768, t.path.STRIDE, WIDTH)
    train = x[:512, keep]
    nuisance = constraints(train, heads, decode(z[:384]))
    d = direction(train[384:], heads)
    if a == SOURCE:
        vectors, rank = fit(d, nuisance)
        edits = {m: u.tolist() for m, u in zip(ARMS, vectors, strict=True)}
    else:
        record = checked(SOURCE)
        if base != record["base"]:
            raise ValueError("Norm or token projections changed")
        edits, rank = record["edits"], record["rank"]
    print(a, "frozen", rank, flush=True)
    test = direction(x[704:, keep], heads)
    files, effects = {}, {}
    states = {BASE: x[512:]}
    for m in ARMS:
        updated = g.copy()
        updated[keep] = g[keep] * (1 + np.array(edits[m]))
        out = model(a, m)
        files[m] = export(src, out, offset, g.tobytes(), updated.tobytes())
        reread, pos = gain(gg, out)
        if pos != offset or not np.array_equal(updated, reread):
            raise ValueError("Reload failure")
        delta = reread.astype(float) / g - 1
        states[m] = states[BASE] * (1 + delta)
        r = delta[keep]
        effects[m] = [
            float(u)
            for u in (
                np.linalg.norm(r),
                np.abs(r).max(),
                d @ r,
                test @ r,
                np.max(np.abs(nuisance @ r)),
            )
        ]
        print(a, m, effects[m], flush=True)
    stack = np.vstack(list(states.values()))
    win = tab.Winners(256, states)
    for start in range(0, tab.VOCAB, tab.BLOCK):
        weights = tab.rows(gg, v, start, WIDTH)
        logits = stack @ weights.T
        for mode, chunk in zip(states, np.split(logits, len(states)), strict=True):
            win.add(mode, start, chunk)
    winners = win.finish()
    winners["native"] = z[512:].tolist()
    summary = scores(winners, tab.labels()[1])
    t.verify(a)
    if cfg != config(a) or not np.array_equal(g, gain(gg, src)[0]):
        raise ValueError("Rollback failed")
    data = {
        "base": base,
        "rank": rank,
        "edits": edits,
        "files": files,
        "effects": effects,
        "winners": winners,
        "scores": summary,
    }
    t.c.save(marker(a), cfg, data, lambda f: checked(a, f, verify=True))
    print(a, summary, passes(summary), flush=True)


def jobs():
    from campaign import Work

    for a in FILES:
        req = (t.tap(a),) if a == SOURCE else (t.tap(a), marker(SOURCE))
        yield Work(
            "common-gain-" + a,
            marker(a),
            ("flock", ".local/action-fit.lock", "./run-block-cut", "--common-gain", a),
            req,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
