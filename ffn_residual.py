"""Use spare GGUF channels to carry output corrections in a standalone model."""

import ctypes
import fcntl
import hashlib
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import ffn_order as o
import matched_width as match
from binding_portable import checksum
from core_calibration import path as moment_path
from inquiry import write
from skills_probe import LAB, digest
from width_study import read

ROOT = o.b.BASE / "residual"
DONE = ROOT / "complete.json"
SOURCE = match.name("core")
FOLDER = LAB / SOURCE / "portable"
PARENT = FOLDER / (match.FMT + ".gguf")
LINEAGE = match.source("core") / "channels.pt"
GRAMS = moment_path("student", 436, 256)
WIDTH, EXTRA = 8352, 96
PAD = WIDTH + EXTRA
HIDDEN, N = 3072, 26
ARMS = {
    "pad": "Empty slots",
    "ranked": "Ranked corrections",
    "random": "Random corrections",
    "fit": "Joint corrections",
}
SEED = 1419728
RIDGE = 0.03
Q3 = 11
BLOCK_BYTES = 110
TYPES = {"Q5_0": 22, "Q8_0": 34}


def fmt(arm):
    if arm not in ARMS:
        raise ValueError("Unknown channel correction")
    return "residual-" + arm


def path(arm):
    return FOLDER / (fmt(arm) + ".gguf")


def spec():
    base = read(PARENT.with_suffix(".json"))
    parent = read(FOLDER.parent / "confirmed.json")
    calibration = read(GRAMS / "complete.json")
    indices = checksum(LINEAGE)
    if (
        base["parameters"] != 3221978112
        or base["sha256"] != parent["q4"]
        or parent["model"] != base["source"]
        or base["bytes"] != 2143632288
        or indices != "ee2a97dafeb1b658867124e325140b143cef8d497469f37cfec307494050ab7b"
        or calibration["tokens"] != 65536
        or calibration["digest"]
        != "53ebae5930ae5937c2149acbdecafbeb9ec26523170d0fcc6204336e35e47170"
    ):
        raise ValueError("Unexpected source or channel identities")
    prior = sum(TYPES.values()) * (N // 2) * HIDDEN * (WIDTH // 32)
    now = N * HIDDEN * (PAD // 256) * BLOCK_BYTES
    extra = 2 * N * EXTRA * (HIDDEN // 256) * 144
    return {
        "source": base["source"],
        "base": base["sha256"],
        "bf16": base["bf16"],
        "source_parameters": base["parameters"],
        "parameters": base["parameters"] + N * EXTRA * HIDDEN * 3,
        "bytes": base["bytes"] - prior + now + extra,
        "lineage": indices,
        "calibration": digest(calibration),
        "library": checksum(o.LIB),
        "ridge": RIDGE,
        "seed": SEED,
        "version": 1,
    }


def pack(x, *, kind=Q3):
    import numpy as np

    if (
        x.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] % 256
        or not x.flags.c_contiguous
    ):
        raise ValueError("Invalid grouped quantization buffer")
    size = {10: 84, 11: 110, 12: 144, 14: 210}[kind]
    f = ctypes.CDLL(str(o.LIB)).ggml_quantize_chunk
    f.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    f.restype = ctypes.c_size_t
    result = np.empty((len(x), x.shape[1] // 256 * size), dtype=np.uint8)

    def encode(pos):
        chunk = x[pos : pos + 96]
        y = result[pos : pos + 96]
        if (
            f(kind, chunk.ctypes.data, y.ctypes.data, 0, len(chunk), x.shape[1], None)
            != y.nbytes
        ):
            raise ValueError("Unexpected block length")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(encode, range(0, len(x), 96)))
    return result


def suffix(gguf, block, target, importance):
    """Optimize just the last six groups of 16, keeping the superblock scale fixed."""
    import numpy as np

    raw = block.copy()
    if (
        raw.shape != (len(target), BLOCK_BYTES)
        or target.shape[1] != EXTRA
        or importance.shape != (EXTRA,)
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid correction")
    d = raw[:, 108:].copy().view("<f2").astype("f4")
    expected = np.zeros_like(target)
    for n in range(6):
        j = 10 + n
        sl = slice(16 * n, 16 * (n + 1))
        truth = target[:, sl]
        best = np.sum(truth**2 * importance[sl], axis=1)
        code = np.zeros(len(raw), dtype=np.uint8)
        level = np.zeros_like(truth, dtype=np.int8)
        for scale in range(-32, 32):
            if scale == 0:
                continue
            step = d * scale
            q = np.clip(np.rint(truth / np.where(step != 0, step, 1)), -4, 3)
            err = np.sum((truth - q * step) ** 2 * importance[sl], axis=1)
            take = err < best
            best[take] = err[take]
            code[take] = scale + 32
            level[take] = q[take]
        # Signed scale index -32 for all-zero levels is also a zero correction.
        expected[:, sl] = level * (d * (code[:, None].astype("f4") - 32))
        raw[:, 96 + j - 8] = (raw[:, 96 + j - 8] & 15) | ((code & 15) << 4)
        shift = 2 * (j // 4)
        off = 104 + j % 4
        raw[:, off] = (raw[:, off] & (255 ^ (3 << shift))) | ((code >> 4) << shift)
        idx = np.arange(16 * j, 16 * (j + 1))
        top, off = idx // 32, idx % 32
        raw[:, off] = (raw[:, off] & (255 ^ (1 << top))) | (
            (level >= 0).astype(np.uint8) << top
        )
        pos = 64 + off
        low = 2 * (top - 4)
        raw[:, pos] = (raw[:, pos] & (255 ^ (3 << low))) | (
            (level.astype(np.uint8) & 3) << low
        )
    qtype = gguf.GGMLQuantizationType.Q3_K
    decoded = gguf.dequantize(raw, qtype)
    if not np.array_equal(decoded[:, -EXTRA:], expected) or not np.array_equal(
        decoded[:, :-EXTRA], gguf.dequantize(block, qtype)[:, :-EXTRA]
    ):
        raise ValueError("Shared weights changed or correction lost")
    return raw, expected


def directory(q):
    return resized_directory(q, WIDTH, PAD, TYPES, spec()["bytes"])


def resized_directory(q, original, target, down_types, expected_bytes):
    widths = [target] * N if isinstance(target, int) else list(target)
    if len(widths) != N or any(v <= 0 or v % 256 for v in widths):
        raise ValueError("Incomplete output blocks")
    header = bytearray(q.data[: q.data_offset])
    field = q.fields["mistral3.feed_forward_length"]
    width_pos = field.offset + sum(a.nbytes for a in field.parts[: field.data[0]])
    if struct.unpack_from("<II", header, width_pos - 4) != (4, original):
        raise ValueError("Wrong intermediate width")
    struct.pack_into("<I", header, width_pos, widths[0])
    cursor = 0
    offsets = {}
    for x in q.tensors:
        flag = x.tensor_type.name
        size = x.n_bytes
        tp = int(x.tensor_type)
        p = x.field.offset + sum(a.nbytes for a in x.field.parts[:4])
        if struct.unpack_from("<IQ", header, p) != (tp, x.data_offset - q.data_offset):
            raise ValueError("Invalid tensor directory")
        if x.name.split(".")[-2] in ("ffn_gate", "ffn_up", "ffn_down"):
            width = widths[int(x.name.split(".")[1])]
            down = ".ffn_down." in x.name
            dims = (original, HIDDEN, 1, 1) if down else (HIDDEN, original, 1, 1)
            if struct.unpack_from("<4Q", header, p - 32) != dims or (
                flag not in down_types if down else flag != "Q4_K"
            ):
                raise ValueError("Invalid matrix type or shape")
            struct.pack_into("<Q", header, p - 32 if down else p - 24, width)
            if down:
                size = HIDDEN * (width // 256) * BLOCK_BYTES
                tp = Q3
            else:
                size = (HIDDEN // 256) * 144 * width
        if size % q.alignment:
            raise ValueError("Unaligned tensor")
        struct.pack_into("<IQ", header, p, tp, cursor)
        offsets[x.name] = (q.data_offset + cursor, size)
        cursor += size
    if cursor + q.data_offset != expected_bytes:
        raise ValueError("Unexpected file size")
    if not isinstance(target, int):
        # GGUF ARRAY of UINT32. Tensor offsets in the directory are relative
        # to the start of tensor data, while write_at uses absolute positions.
        last = q.tensors[-1].field
        end = last.offset + sum(a.nbytes for a in last.parts)
        if (
            end > q.data_offset
            or q.data_offset - end >= q.alignment
            or any(header[end:])
        ):
            raise ValueError("Unexpected directory padding")
        del header[end:]
        header[width_pos - 4 : width_pos + 4] = struct.pack(
            f"<IIQ{N}I", 9, 4, N, *widths
        )
        header.extend(bytes(-len(header) % q.alignment))
        delta = len(header) - q.data_offset
        offsets = {k: (p + delta, size) for k, (p, size) in offsets.items()}
    return header, offsets


def correction(error, gram, indices, chosen):
    import numpy as np

    sub = gram[np.ix_(indices[chosen], indices)]
    normal = sub[:, chosen].astype("f8")
    if not np.allclose(normal, normal.T, atol=1e-7):
        raise ValueError("Asymmetric calibration")
    # Regress the residual of all projection columns onto the duplicated features.
    cross = (error @ sub.T).astype("f8")
    diag = normal.diagonal()
    penalty = np.diag(RIDGE * np.maximum(diag, diag.mean() * 0.01) + 1e-12)
    fitted = np.linalg.solve(normal + penalty, cross.T).T.astype("f4")
    return normal, cross, fitted


def predicted_gain(actual, normal, cross):
    """Decrease in error energy, averaged over the output coordinates."""
    return float(((2 * cross - actual @ normal) * actual).sum() / len(actual))


def write_at(handle, offsets, key, x):
    position, size = offsets[key]
    if x.nbytes != size:
        raise ValueError("Unexpected tensor size")
    handle.seek(position)
    if handle.write(memoryview(x).cast("B")) != size:
        raise ValueError("Short write")


def layer(g, book, layer_id, indices, streams, offsets):
    import numpy as np
    import torch

    key = o.names(layer_id)
    gram_path = GRAMS / f"{layer_id}.pt"
    gram = torch.load(gram_path, mmap=True, weights_only=True).numpy()
    if gram.shape != (9216, 9216) or gram.dtype != np.float32:
        raise ValueError("Unexpected calibration")
    importance = gram.diagonal()[indices]
    if not np.isfinite(importance).all() or np.min(importance) < 0:
        raise ValueError("Invalid activity")
    down = book[key[2]]
    old = g.dequantize(down.data.reshape(HIDDEN, -1), down.tensor_type)
    compressed = pack(np.pad(old, ((0, 0), (0, EXTRA))))
    values = g.dequantize(compressed, g.GGMLQuantizationType.Q3_K)
    if np.any(values[:, WIDTH:] != 0) or not np.isfinite(values).all():
        raise ValueError("Nonzero spare channels")
    error = old - values[:, :WIDTH]
    del old, values
    score = np.mean(np.square(error), axis=0, dtype=np.float64) * importance
    ranked = np.argsort(-score, kind="stable")[:EXTRA]
    random = np.random.default_rng(SEED + layer_id).permutation(WIDTH)[:EXTRA]
    if np.unique(ranked).size != EXTRA or not score.sum() > 0:
        raise ValueError("Invalid residual rank")
    last = compressed[:, -BLOCK_BYTES:].copy()
    results = {}
    for selected, arms in ((ranked, ("pad", "ranked", "fit")), (random, ("random",))):
        normal, cross, fit = correction(error, gram, indices, selected)
        for arm in arms:
            target = fit if arm == "fit" else error[:, selected]
            if arm == "pad":
                adjusted = last
                actual = np.zeros_like(target)
            else:
                adjusted, actual = suffix(g, last, target, importance[selected])
            compressed[:, -BLOCK_BYTES:] = adjusted
            hashes = []
            for k in key[:2]:
                main = book[k].data.reshape(WIDTH, -1)
                extended = np.concatenate((main, main[selected]))
                write_at(streams[arm], offsets, k, extended)
                hashes.append(hashlib.sha256(extended).hexdigest())
            write_at(streams[arm], offsets, key[2], compressed)
            hashes.append(hashlib.sha256(compressed).hexdigest())
            results[arm] = {
                "layer": layer_id,
                "tensors": hashes,
                "selection": selected.tolist(),
                "calibration": checksum(gram_path)
                if arm == "pad"
                else results["pad"]["calibration"],
                "gain": predicted_gain(actual, normal, cross),
                "before": float(score.sum()),
                "covered": float(score[selected].sum() / score.sum()),
            }
    return results


def checked(arm):
    data = read(path(arm).with_suffix(".json"))
    if (
        any(data[k] != v for k, v in spec().items())
        or data["format"] != fmt(arm)
        or path(arm).stat().st_size != data["bytes"]
        or len(data["sha256"]) != 64
        or len(data["layers"]) != N
    ):
        raise ValueError("Changed residual export")
    for i, row in enumerate(data["layers"]):
        if (
            row["layer"] != i
            or not math.isfinite(row["gain"])
            or not 0 < row["covered"] <= 1
            or not 0 < row["before"] < math.inf
            or (arm == "pad" and row["gain"] != 0)
            or len(set(row["selection"])) != EXTRA
            or len(row["selection"]) != EXTRA
            or not all(0 <= v < WIDTH for v in row["selection"])
            or len(row["tensors"]) != 3
            or any(len(v) != 64 for v in [*row["tensors"], row["calibration"]])
        ):
            raise ValueError("Malformed channel corrections")
    return data


def verified(arm):
    meta = checked(arm)
    if (
        read(DONE)[arm] != meta["sha256"]
        or read(FOLDER / "BF16.json")["sha256"] != meta["bf16"]
    ):
        raise ValueError("Unmatched residual run")
    return meta


def reload(g, header, book, file, logs):
    import numpy as np

    reader = g.GGUFReader(str(file))
    if bytes(reader.data[: reader.data_offset]) != header:
        raise ValueError("Header mismatch")
    expected = {
        k: h
        for row in logs
        for k, h in zip(o.names(row["layer"]), row["tensors"], strict=True)
    }
    for k, tensor in o.table(reader).items():
        if k in expected:
            if hashlib.sha256(tensor.data).hexdigest() != expected[k]:
                raise ValueError("Changed projection")
        elif not np.array_equal(book[k].data, tensor.data):
            raise ValueError("Unrelated matrix change")


def build():
    import numpy as np
    import torch

    meta = spec()
    if checksum(PARENT) != meta["base"]:
        raise ValueError("Wrong source")
    g = o.tensors.library()
    if int(g.GGMLQuantizationType.Q3_K) != Q3 or g.GGML_QUANT_SIZES[
        g.GGMLQuantizationType.Q3_K
    ] != (256, BLOCK_BYTES):
        raise ValueError("Unexpected Q3_K encoding")
    ids = torch.load(LINEAGE, weights_only=True).numpy()
    if (
        ids.shape != (N, WIDTH)
        or ids.min() < 0
        or ids.max() >= 9216
        or not np.all(np.diff(ids, axis=1) > 0)
    ):
        raise ValueError("Invalid ancestry")
    source = g.GGUFReader(str(PARENT))
    book = o.table(source)
    header, offsets = directory(source)
    print("Checked source", meta["bytes"], flush=True)
    changed = {k for i in range(N) for k in o.names(i)}
    temp = {k: path(k).with_suffix(".partial") for k in ARMS}
    logs = {k: [] for k in ARMS}
    with ExitStack() as files:
        streams = {k: files.enter_context(f.open("wb")) for k, f in temp.items()}
        for out in streams.values():
            out.write(header)
            for key, x in book.items():
                if key not in changed:
                    write_at(out, offsets, key, x.data)
        for i in range(N):
            result = layer(g, book, i, ids[i], streams, offsets)
            for k, v in result.items():
                logs[k].append(v)
            print("Verified correction", i + 1, "of", N, flush=True)
            write(ROOT / "layers.partial", logs)
    for k, file in temp.items():
        reload(g, header, book, file, logs[k])
        sha = checksum(file)
        if path(k).exists() and checksum(path(k)) != sha:
            raise ValueError("Previously saved model differs")
        file.replace(path(k))
        write(
            path(k).with_suffix(".json"),
            {**meta, "format": fmt(k), "sha256": sha, "layers": logs[k]},
        )
        print("Verified", k, checked(k)["bytes"], flush=True)
    if checksum(PARENT) != meta["base"]:
        raise ValueError("Source changed")
    write(DONE, {k: checked(k)["sha256"] for k in ARMS})


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.exists():
            build()
        if read(DONE) != {k: checked(k)["sha256"] for k in ARMS} or any(
            checksum(path(k)) != checked(k)["sha256"] for k in ARMS
        ):
            raise ValueError("Unverified outputs")
