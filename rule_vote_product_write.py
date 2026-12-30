"""Program two existing gated channels in private quantized GGUF copies."""

import ctypes
import hashlib
from pathlib import Path

import rule_vote_project as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = p.ROOT / "pair"
DONE = ROOT / "export.json"
LIB = Path(".local/llama.cpp/build/bin/libggml-base.so")
LAYERS = (11, 25)
SIGNS = {"on": 1, "off": 0, "reverse": -1}


class Pair:
    def __init__(self, base, label):
        self.base = base
        self.width = base.width
        self.ROOT = ROOT / base.width
        self.DONE = DONE
        self.PARENT = base.PARENT
        self.prefix = "gatepair" + label
        self.mapping = {
            f"{self.prefix}-{n}-{key}": (n, value)
            for n in LAYERS
            for key, value in SIGNS.items()
        }
        self.ARMS = tuple(self.mapping)
        self.reset = self.prefix + "-origin"
        self.CONTROLS = {
            k: (self.PARENT, *(m for m in self.ARMS if m != k)) for k in self.ARMS
        }

    def model(self, k):
        if k not in self.ARMS:
            raise ValueError("Unknown paired channels")
        return self.ROOT / (k + ".base.gguf")

    def path(self, k):
        site, _ = self.mapping[k]
        return self.ROOT / (str(site) + ".gguf")

    def records(self):
        return records()


SMALL = Pair(p.SMALL, "138")
WIDE = Pair(p.WIDE, "162")
STUDIES = (SMALL, WIDE)


def config():
    import rule_vote_factors as f

    return {
        "version": 1,
        "weights": p.config()["parent"],
        "selection": read(f.FIT)["digest"],
        "library": checksum(LIB),
        "layers": list(LAYERS),
        "signs": SIGNS,
    }


def quantize(rows):
    import numpy as np

    x = np.ascontiguousarray(rows, dtype="<f4")
    if x.shape != (2, p.DIM) or not np.isfinite(x).all():
        raise ValueError("Wrong gate rows")
    out = np.zeros((2, 12 * 144), dtype="u1")
    q = ctypes.CDLL(str(LIB)).quantize_row_q4_K_ref
    q.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    q.restype = None
    q(x.ctypes.data, out.ctypes.data, x.size)
    return out


def q3_step(buf, i):

    block = buf[:, (i // 256) * 110 : (i // 256 + 1) * 110]
    j = i % 256 // 16
    high = (block[:, 104 + j % 4] >> (2 * (j // 4))) & 3
    low = (block[:, 96 + j % 8] >> (4 * (j // 8))) & 15
    level = ((high << 4) | low).astype("i") - 32
    return level * block[:, 108:].copy().view("<f2").ravel().astype("d")


def q3_write(buf, i, codes):
    import numpy as np

    if (
        i < 0
        or i >= buf.shape[1] // 110 * 256
        or codes.shape != (len(buf),)
        or not ((codes >= -3) & (codes <= 3)).all()
    ):
        raise ValueError("Code exceeds symmetric range")
    offset = (i // 256) * 110
    j = i % 256
    x = offset + j % 32
    q = offset + 32 + 32 * (j // 128) + j % 32
    h = j // 32
    lo = 2 * ((j // 32) % 4)
    buf[:, x] = (buf[:, x] & (255 ^ (1 << h))) | ((codes >= 0).astype("u1") << h)
    buf[:, q] = (buf[:, q] & (255 ^ (3 << lo))) | ((codes.astype(np.uint8) & 3) << lo)


def replace_columns(gg, old, pair, goal, sign):
    import numpy as np

    if pair[0] // 16 != pair[1] // 16 or pair[0] == pair[1] or sign not in (-1, 0, 1):
        raise ValueError("Need two different channels sharing the scale")
    scale = q3_step(old, pair[0])
    raw = old.copy()
    rounded = np.divide(goal, scale, out=np.zeros_like(scale), where=scale != 0)
    codes = np.rint(rounded).clip(-3, 3).astype("i")
    for j, power in zip(pair, (sign, -sign), strict=True):
        q3_write(raw, j, codes * power)
    # Check every decoded output coordinate independently using the GGUF reader.
    kind = gg.GGMLQuantizationType.Q3_K
    for start in range(0, len(old), 128):
        sl = slice(start, start + 128)
        target = gg.dequantize(old[sl], kind)
        target[:, pair[0]] = sign * codes[sl] * scale[sl]
        target[:, pair[1]] = -sign * codes[sl] * scale[sl]
        if not np.array_equal(target, gg.dequantize(raw[sl], kind)):
            raise ValueError("Nonlocal column edit")
    return raw, codes * scale


def weakest(z, col_norm):
    import numpy as np

    risk = (z * z).mean(axis=0) * col_norm**2
    if risk.size % 16 or not np.isfinite(risk).all():
        raise ValueError("Invalid channel count")
    pairs = np.argsort(risk.reshape(-1, 16), axis=1, kind="stable")[:, :2]
    pairs += 16 * np.arange(len(pairs))[:, None]
    best = pairs[risk[pairs].sum(axis=1).argmin()]
    return sorted(map(int, best)), float(risk[best].sum() / risk.sum())


def train(s, site, gg, tables, mats):
    import numpy as np

    import rule_vote_factors as f

    d = f.d
    key = f"blk.{site}.ffn_"
    names = [key + t + ".weight" for t in ("gate", "up", "down", "norm")]
    gate, up, down, norm = [tables[t] for t in names]
    if [int(t.tensor_type) for t in (gate, up, down, norm)] != [12, 12, 11, 0]:
        raise ValueError("Unexpected packing")
    raw = down.data.reshape(p.DIM, -1)
    state = d.training(s.width)
    x = f.normalize(state[:, 2 * site])
    pre = (x * norm.data.ravel()).astype("f")
    g = p.project(gg, gate, pre)
    z = g / (1 + np.exp(-g)) * p.project(gg, up, pre)
    factors = [n + ".lora_a" for n in names[:3]]
    if any(n in mats for n in factors[:2]):
        raise ValueError("Additional gate factor")
    adapter = factors[2]
    result = dict(mats)
    norms = []
    for start in range(0, p.DIM, 128):
        sl = slice(start, start + 128)
        part = gg.dequantize(raw[sl], down.tensor_type).astype("f")
        if adapter in mats:
            part += (
                2 * mats[adapter[:-1] + "b"][sl].astype("f") @ mats[adapter].astype("f")
            )
        norms.append((part * part).sum(axis=0, dtype="d"))
    col_norm = np.sqrt(np.stack(norms).sum(axis=0))
    pair, loss = weakest(z, col_norm)
    if adapter in mats:
        result[adapter] = mats[adapter].copy()
        result[adapter][:, pair] = 0
    w = x.T @ f.ridge(x @ x.T, f.labels(d.labels(), 3)[:, 1:])
    gains = norm.data.ravel().astype("d")
    if not np.all(gains != 0):
        raise ValueError("Zero normalization scale")
    op, value = (w / gains[:, None]).T
    h = p.head(gg, tables)
    write = p.write_direction(h)
    alpha = float(np.median(col_norm) / np.linalg.norm(write))
    strength = 2 * float(np.median(p.rms(state[:, 51]))) / alpha
    changes = {}
    for matrix, rows in ((gate, [op, -op]), (up, [strength * value] * 2)):
        packed = quantize(rows)
        for j, val in zip(pair, packed, strict=True):
            changes[int(matrix.data_offset) + j * len(val)] = val.tobytes()
    return (
        pair,
        changes,
        down,
        alpha * write,
        result,
        {"risk": loss, "scale": strength, "alpha": alpha},
    )


def copy_changed(src, dest, edits):
    # Check every byte outside the explicit edits without keeping a GGUF in RAM.
    tmp = dest.with_suffix(".pending")
    sha = hashlib.sha256()
    with src.open("rb") as inp, tmp.open("wb") as out:

        def copy(n):
            if n < 0:
                raise ValueError("Overlapping patch")
            while n:
                block = inp.read(min(n, 4 * 1024**2))
                if not block:
                    raise ValueError("Truncated source")
                sha.update(block)
                out.write(block)
                n -= len(block)

        for offset, data in sorted(edits.items()):
            copy(offset - inp.tell())
            inp.seek(len(data), 1)
            out.write(data)
            sha.update(data)
        copy(src.stat().st_size - inp.tell())
    if tmp.stat().st_size != src.stat().st_size or checksum(tmp) != sha.hexdigest():
        raise ValueError("Changed GGUF copy")
    tmp.replace(dest)
    return sha.hexdigest()


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Missing agreement with the frozen readout")
    if set(data["files"]) != {k for s in STUDIES for k in s.ARMS}:
        raise ValueError("Missing export")
    for s in STUDIES:
        parent = p.parent(s.base)
        models = set()
        for k in s.ARMS:
            r = data["files"][k]
            if (
                r["model"] in models
                or r["model"] == parent["model"]
                or r["sha256"] != checksum(s.path(k))
                or r["bytes"] != s.model(k).stat().st_size + s.path(k).stat().st_size
                or any(
                    r[name] != parent[name]
                    for name in ("parameters", "widths", "adapter", "bytes")
                )
            ):
                raise ValueError("Different physical footprint")
            models.add(r["model"])
    return data


def run():
    import numpy as np

    import rule_vote_factors as f

    f.d.tr.checked()
    f.d.compact.checked()
    selected = f.selected()
    cfg = config()
    data = {"files": {}, "sites": {}}
    for s in STUDIES:
        if selected[s.width]["selection"]["product"] != 11:
            raise ValueError("Layer selection drift")
        s.ROOT.mkdir(exist_ok=True, parents=True)
        parent = p.parent(s.base)
        gg, mats, tables = p.weights(s.base)
        for site in LAYERS:
            pair, changes, target, u, result, meta = train(s, site, gg, tables, mats)
            raw = target.data.reshape(p.DIM, -1)
            print("Fitted", s.width, site, pair, meta, flush=True)
            for k, (n, sign) in s.mapping.items():
                if n != site:
                    continue
                if sign == 1:
                    p.span.rank.save_adapter(gg, s.path(k), result, 32)
                down, actual = replace_columns(gg, raw, pair, u, sign)
                if sign == 1:
                    cos = (u @ actual) / (np.linalg.norm(u) * np.linalg.norm(actual))
                    if not 0 < cos <= 1.00001:
                        raise ValueError("Reversed or vanishing direction")
                    data["sites"][k] = {**meta, "cosine": float(cos), "pair": pair}
                edits = {**changes, int(target.data_offset): down.tobytes()}
                sha = copy_changed(p.files(s.width)[0], s.model(k), edits)
                fresh = gg.GGUFReader(str(s.model(k)))
                if len(fresh.tensors) != len(tables):
                    raise ValueError("Wrong tensor count")
                with s.model(k).open("rb") as stream:
                    for offset, buf in edits.items():
                        stream.seek(offset)
                        if stream.read(len(buf)) != buf:
                            raise ValueError("Changed code after reload")
                data["files"][k] = {
                    **{
                        name: parent[name]
                        for name in ("widths", "parameters", "bytes", "adapter")
                    },
                    "model": sha,
                    "sha256": checksum(s.path(k)),
                }
                print("Reloaded", k, flush=True)
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    records(tmp)
    tmp.replace(DONE)


if __name__ == "__main__":
    run()
