"""Budget bits by counterfactual distortion while fixing the wider student's topology."""

import math
import random
import struct

import rule_vote_conditional as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = c.WIDE
PARENT = s.ARMS[1]
ROOT = c.ROOT / "bits"
SCORES = ROOT / "scores.json"
DONE = ROOT / "export.json"
SEED = 317041
TARGET = 260
VOCAB = "token_embd.weight"
GUIDED, SHUFFLE, FFN, TABLE = ARMS = (
    "bits-guided",
    "bits-shuffle",
    "bits-ffn",
    "bits-table",
)
reset = "bits-origin"
CONTROLS = {k: (PARENT, *(a for a in ARMS if a != k)) for k in ARMS}


def model(k):
    if k not in ARMS:
        raise ValueError("Unknown precision plan")
    return ROOT / (k + ".base.gguf")


def path(k):
    model(k)
    return s.path(PARENT)


def config():
    import rule_vote_wait as wait

    return {
        "version": 1,
        "parent": read(s.DONE)["digest"],
        "seed": SEED,
        "target": TARGET,
        "complete": read(wait.tr.DONE)["trace"],
        "pending": read(wait.marker(s.width))["hashes"],
        "library": checksum(c.w.LIB),
    }


def inputs(i):
    return [f"blk.{i}.ffn_{part}.weight" for part in ("gate", "up")]


def buffer(name):
    return ROOT / (name + ".q3")


def convert(gg, t, x=None):
    """Stream the vocabulary. Only materialize dot products for the two FFN inputs."""
    import numpy as np

    import ffn_residual as f

    data = t.data.reshape(t.data.shape[-2], -1)
    if t.tensor_type.name != ("Q6_K" if t.name == VOCAB else "Q4_K") or data.shape[
        1
    ] != (2520 if t.name == VOCAB else 1728):
        raise ValueError("Unexpected source type")
    if x is not None:
        a, b = (np.empty((len(x), len(data)), dtype="f") for _ in range(2))
    dest = buffer(t.name)
    tmp = dest.with_suffix(".pending")
    with tmp.open("wb") as out:
        for i in range(0, len(data), 768):
            sl = slice(i, i + 768)
            original = np.ascontiguousarray(
                gg.dequantize(data[sl], t.tensor_type), dtype="f"
            )
            packed = f.pack(original, kind=11)
            if out.write(packed) != packed.nbytes:
                raise ValueError("Short quantized block")
            if x is not None:
                a[:, sl] = x @ original.T
                b[:, sl] = x @ gg.dequantize(packed, gg.GGMLQuantizationType.Q3_K).T
    if tmp.stat().st_size != len(data) * 1320:
        raise ValueError("Wrong packed length")
    tmp.replace(dest)
    if x is not None:
        return a, b


def costs(err, y):
    """Normalize four error energies separately. Each nine-row block fixes a station and subject."""
    import numpy as np

    def views(z):
        r = z[:216].reshape(24, 3, 3, -1)
        return z[:216], z[216:], r[:, 2] - r[:, 0], r[:, :, 0, None] - r[:, :, 1:]

    def power(z):
        return float(np.sum(z * z, dtype="d"))

    if err.shape != y.shape or len(y) != 324 or not np.isfinite(err).all():
        raise ValueError("Invalid capture")
    return [power(a) / power(b) for a, b in zip(views(err), views(y), strict=True)]


def measure(gg, tables, mats, i, traces):
    import numpy as np

    import rule_vote_wait as wait

    states = np.concatenate(
        [
            np.concatenate(
                [
                    a[j : j + n, 2 * i : 2 * i + 2]
                    for a, j, n in (
                        (traces[0], fold * 216, 216),
                        (traces[1], fold * 108, 108),
                    )
                ]
            )
            for fold in (0, 1)
        ]
    )
    residual, y = states[:, 0], states[:, 1]
    x = (
        wait.f.normalize(residual) * tables[f"blk.{i}.ffn_norm.weight"].data.ravel()
    ).astype("f")
    gate, up = (convert(gg, tables[n], x) for n in inputs(i))
    g = [a / (1 + np.exp(-np.clip(a, -80, 80))) for a in gate]
    name = f"blk.{i}.ffn_down.weight"
    z = g[0] * up[0]
    # One joint projection includes the actual interaction when both inputs change.
    joined = np.vstack([z, g[1] * up[0] - z, g[0] * up[1] - z, g[1] * up[1] - z])
    out = c.w.p.project(gg, tables[name], joined)
    if name + ".lora_a" in mats:
        a, b = (mats[name + ".lora_" + suffix].astype("f") for suffix in "ab")
        if a.shape != (4, z.shape[1]) or b.shape != (3072, 4):
            raise ValueError("Wrong rank")
        out += 2 * ((joined @ a.T) @ b.T)
    reference, *diffs = np.split(out, 4)
    rel = float(
        np.linalg.norm(reference - (y - residual)) / np.linalg.norm(y - residual)
    )
    if not math.isfinite(rel) or rel > 0.2:
        raise ValueError(f"Invalid residual reconstruction at layer {i} ({rel})")
    rows = [
        [costs(v[sl], y[sl]) for v in diffs] for sl in (slice(0, 324), slice(324, 648))
    ]
    return {"error": rel, "fit": rows[0], "check": rows[1]}


def source(gg):
    info = s.records()["files"][PARENT]
    src = s.model(PARENT)
    if checksum(src) != info["model"] or checksum(path(GUIDED)) != info["sha256"]:
        raise ValueError("Changed source")
    q = gg.GGUFReader(str(src))
    if list(q.fields["mistral3.feed_forward_length"].contents()) != info["widths"]:
        raise ValueError("Wrong layout")
    return q, info


def calibrate():
    import numpy as np

    import bit_tensors
    import rule_vote_wait as wait

    ROOT.mkdir(exist_ok=True, parents=True)
    gg = bit_tensors.library()
    q, info = source(gg)
    tables = {t.name: t for t in q.tensors}
    adapter = gg.GGUFReader(str(path(GUIDED)))
    mats = {t.name: t.data.copy() for t in adapter.tensors}
    if float(adapter.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8 or any(
        ".ffn_down." not in k for k in mats
    ):
        raise ValueError("Unaccounted projection")
    wait.tr.checked()
    wait.checked(s.width)
    cfg = config()
    traces = [
        np.memmap(file, mode="r", dtype="<f4", shape=(n, wait.tr.STRIDE // 4))[
            :, : 52 * 3072
        ].reshape(n, 52, 3072)
        for file, n in (
            (wait.tr.TRACE, 432),
            (wait.marker(s.width).with_suffix(".bin"), 216),
        )
    ]
    stats = []
    hashes = {}
    for i in range(25):
        stat = measure(gg, tables, mats, i, traces)
        stats.append(stat)
        hashes.update({k: checksum(buffer(k)) for k in inputs(i)})
        print("Layer", i, "reconstruction", round(stat["error"], 5), flush=True)
    convert(gg, tables[VOCAB])
    hashes[VOCAB] = checksum(buffer(VOCAB))
    data = {"scores": stats, "hashes": hashes}
    if cfg != config() or checksum(s.model(PARENT)) != info["model"]:
        raise ValueError("Source changed during scan")
    tmp = SCORES.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    tmp.replace(SCORES)
    print("Calibrated", len(hashes), "matrices", flush=True)


def choose(widths, scores, target=TARGET):
    """Exact byte budget. Bit 0 selects gate, bit 1 selects up. Score both jointly."""
    paths = {0: (0.0, ())}
    for width, losses in zip(widths, scores, strict=True):
        if (
            len(losses) != 3
            or any(not math.isfinite(x) or x < 0 for x in losses)
            or width <= 0
            or width % 768
        ):
            raise ValueError("Invalid choices")
        nxt = {}
        for cost, (score, track) in paths.items():
            for mode, loss in enumerate((0.0, *losses)):
                new = cost + mode.bit_count() * (width // 768)
                if new <= target:
                    value = (score + loss, track + (mode,))
                    if new not in nxt or value < nxt[new]:
                        nxt[new] = value
        paths = nxt
    if target not in paths:
        raise ValueError("Impossible packing budget")
    return list(paths[target][1])


def shuffle(widths, chosen):
    rng = random.Random(SEED)
    out = chosen.copy()
    for w in sorted(set(widths)):
        ids = [i for i, n in enumerate(widths) if n == w]
        src = ids.copy()
        rng.shuffle(src)
        for i, j in zip(ids, src, strict=True):
            out[i] = chosen[j]
    return out


def plans(info):
    doc = read(SCORES)
    data = doc["data"]
    stats = data["scores"]
    widths = info["widths"][:-1]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or len(stats) != 25
        or len(widths) != 25
        or set(data["hashes"]) != {VOCAB, *(k for i in range(25) for k in inputs(i))}
    ):
        raise ValueError("Wrong calibration")
    for item in stats:
        if not 0 <= item["error"] <= 0.2:
            raise ValueError("Different activations")
        for fold in ("fit", "check"):
            if len(item[fold]) != 3 or any(
                len(r) != 4 or not all(math.isfinite(a) and a >= 0 for a in r)
                for r in item[fold]
            ):
                raise ValueError("Invalid error measurement")
    pick = choose(widths, [[sum(row) for row in st["fit"]] for st in stats])
    rotated = shuffle(widths, pick)
    if rotated == pick:
        raise ValueError("Duplicate control")
    result = {}
    for arm, modes in zip(ARMS, (pick, rotated, pick, [0] * 25), strict=True):
        keys = [
            n
            for i, m in enumerate(modes)
            for j, n in enumerate(inputs(i))
            if m & (1 << j)
        ]
        if arm != FFN:
            keys.append(VOCAB)
        scores = {
            fold: [
                sum(st[fold][m - 1][j] for m, st in zip(modes, stats, strict=True) if m)
                for j in range(4)
            ]
            for fold in ("fit", "check")
        }
        result[arm] = {"keys": {k: data["hashes"][k] for k in keys}, **scores}
    return result


def expected(info, k):
    return (
        info["bytes"]
        - (0 if k == FFN else 131072 * 12 * 100)
        - (0 if k == TABLE else TARGET * 768 * 12 * 34)
    )


def directory(q, keys):
    header = bytearray(q.data[: q.data_offset])
    cursor = 0
    offsets = {}
    for t in q.tensors:
        p = t.field.offset + sum(a.nbytes for a in t.field.parts[:4])
        kind, size = int(t.tensor_type), int(t.n_bytes)
        if struct.unpack_from("<IQ", header, p) != (
            kind,
            t.data_offset - q.data_offset,
        ):
            raise ValueError("Unexpected source directory")
        if t.name in keys:
            if kind != (14 if t.name == VOCAB else 12) or t.n_elements % 256:
                raise ValueError("Wrong type for precision change")
            kind, size = 11, int(t.n_elements) // 256 * 110
        if size % q.alignment:
            raise ValueError("Unaligned packed tensor")
        struct.pack_into("<IQ", header, p, kind, cursor)
        offsets[t.name] = (q.data_offset + cursor, size)
        cursor += size
    if not set(keys) <= offsets.keys():
        raise ValueError("Missing tensor")
    return header, offsets


def export(gg, q, info, k, plan):
    import numpy as np

    import ffn_residual as f

    keys = plan["keys"]
    header, offsets = directory(q, keys)
    tmp = model(k).with_suffix(".partial")

    def value(t):
        if t.name in keys:
            return np.memmap(buffer(t.name), mode="r", dtype="u1")
        return t.data

    with tmp.open("wb") as out:
        out.write(header)
        for t in q.tensors:
            f.write_at(out, offsets, t.name, value(t))
    new = gg.GGUFReader(str(tmp))
    if bytes(new.data[: new.data_offset]) != header or tmp.stat().st_size + info[
        "adapter"
    ] != expected(info, k):
        raise ValueError("Different deployment size")
    for orig, t in zip(q.tensors, new.tensors, strict=True):
        if (
            orig.name != t.name
            or not np.array_equal(orig.shape, t.shape)
            or int(t.tensor_type) != (11 if t.name in keys else int(orig.tensor_type))
            or not np.array_equal(t.data.ravel(), value(orig).ravel())
        ):
            raise ValueError("Different physical copy")
    sha = checksum(tmp)
    if model(k).exists() and checksum(model(k)) != sha:
        raise ValueError("Different previous file")
    tmp.replace(model(k))
    print("Reloaded", k, expected(info, k), "bytes", flush=True)
    return dict(info, model=sha, bytes=expected(info, k))


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    info = s.records()["files"][PARENT]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or data["plans"] != plans(info)
        or set(data["files"]) != set(ARMS)
        or checksum(path(GUIDED)) != info["sha256"]
    ):
        raise ValueError("Different deployment manifest")
    seen = {info["model"]}
    for k in ARMS:
        rec = data["files"][k]
        if (
            rec["model"] in seen
            or rec != dict(info, model=rec["model"], bytes=expected(info, k))
            or model(k).stat().st_size + path(k).stat().st_size != rec["bytes"]
        ):
            raise ValueError("Invalid physical file")
        seen.add(rec["model"])
    return data


def run():
    import bit_tensors

    if not SCORES.exists():
        calibrate()
    gg = bit_tensors.library()
    q, info = source(gg)
    allocation = plans(info)
    for k, sha in read(SCORES)["data"]["hashes"].items():
        if checksum(buffer(k)) != sha:
            raise ValueError("Changed candidate")
    data = {
        "plans": allocation,
        "files": {k: export(gg, q, info, k, allocation[k]) for k in ARMS},
    }
    if checksum(s.model(PARENT)) != info["model"]:
        raise ValueError("Changed parent")
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": config(), "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
