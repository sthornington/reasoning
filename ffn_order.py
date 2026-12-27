"""Repack gated intermediate channels using linked permutations before Q2_K."""

import ctypes
import fcntl
import hashlib
import math
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor

import bit_calibrate as b
import bit_export as export
import bit_tensors as tensors
from binding_portable import BINS, checksum, recipe
from inquiry import write
from width_study import read

ROOT = b.BASE / "order"
LIB = BINS / "libggml-base.so"
ARMS = {
    "energy": "Activation energy",
    "profile": "Weight profiles",
    "spread": "Dispersed energy",
    "random": "Random units",
    "blocks": "Whole blocks",
}
SEED = 237424
WIDTH = 9216
HIDDEN = 3072
N = 26
BLOCK = 256
SUB = 16


def fmt(arm):
    if arm not in ARMS:
        raise ValueError("Unknown order")
    return "ffn-order-" + arm


def path(arm):
    return b.FOLDER / (fmt(arm) + ".gguf")


def spec(arm):
    base = read(export.DONE)["aligned"]
    return {
        **recipe(b.SOURCE, fmt(arm)),
        "arm": arm,
        "version": 1,
        "seed": SEED,
        "bf16": base["bf16"],
        "base": base["sha256"],
        "matrix": b.checked()["files"]["aligned"],
        "library": checksum(LIB),
        "bytes": base["bytes"],
    }


def matrix():
    import numpy as np

    data = {}
    with b.matrix("aligned").open("rb") as f:

        def number():
            return struct.unpack("<i", f.read(4))[0]

        if number() != len(b.inventory()):
            raise ValueError("Missing calibration")
        for key, width in b.inventory().items():
            if f.read(number()).decode() != key or number() != 1 or number() != width:
                raise ValueError("Invalid importance layout")
            a = np.frombuffer(f.read(4 * width), dtype="<f4")
            if (
                len(a) != width
                or not np.all(np.isfinite(a))
                or np.min(a) < 0
                or not np.max(a) > 0
            ):
                raise ValueError("Bad weights")
            data[key] = a
        if f.read():
            raise ValueError("Unexpected data")
    return data


def orders(importance, down, seed):
    import numpy as np

    rows, n = down.shape
    if n % BLOCK or rows % 32 or importance.shape != (n,) or np.min(importance) < 0:
        raise ValueError("Invalid layer geometry")
    # Make a compact profile of down-projection magnitudes for each hidden unit.
    features = np.sqrt(np.mean(np.square(down).reshape(32, rows // 32, n), axis=1)).T
    features = np.log(np.maximum(features, 1e-16))

    # Split on the output band with the greatest log-magnitude variance.
    def split(ids):
        if len(ids) <= SUB:
            return ids
        axis = np.argmax(features[ids].var(axis=0))
        ordered = ids[np.argsort(features[ids, axis], kind="stable")]
        k = (len(ids) // (2 * SUB)) * SUB
        return np.concatenate((split(ordered[:k]), split(ordered[k:])))

    rng = np.random.default_rng(seed)
    blocks = rng.permutation(n // BLOCK)
    energy = np.argsort(-importance, kind="stable")
    result = {
        "energy": energy,
        "spread": energy.reshape(SUB, BLOCK // SUB, n // BLOCK)
        .transpose(2, 1, 0)
        .ravel(),
        "profile": split(np.arange(n)),
        "random": rng.permutation(n),
        "blocks": (blocks[:, None] * BLOCK + np.arange(BLOCK)).ravel(),
    }
    if not all(np.array_equal(np.sort(v), np.arange(n)) for v in result.values()):
        raise ValueError("Repeated unit")
    return result


def floats(t):
    if t.tensor_type.name != "BF16":
        raise ValueError("Not BF16")
    return (t.data.view("<u2").astype("<u4") << 16).view("<f4")


def pack(weights, importance):
    import numpy as np

    if (
        weights.ndim != 2
        or weights.shape[1] != WIDTH
        or importance.shape != (WIDTH,)
        or weights.dtype != np.float32
        or importance.dtype != np.float32
        or not weights.flags.c_contiguous
        or not importance.flags.c_contiguous
    ):
        raise ValueError("Invalid packing buffer")
    f = ctypes.CDLL(str(LIB)).ggml_quantize_chunk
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
    out = np.empty((len(weights), WIDTH // BLOCK * 84), dtype=np.uint8)

    def chunk(start):
        x = weights[start : start + 96]
        target = out[start : start + 96]
        if (
            f(
                10,
                x.ctypes.data,
                target.ctypes.data,
                0,
                len(x),
                WIDTH,
                importance.ctypes.data,
            )
            != target.nbytes
        ):
            raise ValueError("Changed Q2_K size")

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(chunk, range(0, len(weights), 96)))
    return out


def table(reader):
    book = {t.name: t for t in reader.tensors}
    if len(book) != 236 or set(book) != set(tensors.native_names()):
        raise ValueError("Invalid architecture")
    return book


def linked(gate, up, down, idx):
    import numpy as np

    n = down.shape[1]
    inv = np.argsort(idx)
    if (
        gate.shape != up.shape
        or up.shape != (n, down.shape[0])
        or not np.array_equal(idx[inv], np.arange(n))
    ):
        raise ValueError("Broken permutation")
    new = (gate[idx], up[idx], np.ascontiguousarray(down[:, idx]))
    if not (
        np.array_equal(new[0][inv], gate)
        and np.array_equal(new[1][inv], up)
        and np.array_equal(new[2][:, inv], down)
    ):
        raise ValueError("Failed inverse")
    return new


def check_function(old, new, vector):
    import numpy as np

    def evaluate(values):
        gate, up, down = values
        a = gate.astype(np.float64) @ vector
        z = (a / (1 + np.exp(-a))) * (up.astype(np.float64) @ vector)
        return down.astype(np.float64) @ z

    reference = evaluate(old)
    trial = evaluate(new)
    relative = float(
        np.linalg.norm(trial - reference) / max(1e-30, np.linalg.norm(reference))
    )
    if not math.isfinite(relative) or relative > 1e-10:
        raise ValueError("Changed unquantized computation")
    return relative


def names(layer):
    return [f"blk.{layer}.ffn_{part}.weight" for part in ("gate", "up", "down")]


def error(gguf, raw, order, importance, down):
    import numpy as np

    # Channel-diagonal estimate of error in the projection. Covariances are excluded.
    values = gguf.dequantize(raw, gguf.GGMLQuantizationType.Q2_K)
    mse = np.square(values - down).mean(axis=0, dtype=np.float64)
    return [float(mse.mean()), float(np.average(mse, weights=importance[order]))]


def verify_info(arm, info):
    if (
        any(info[k] != v for k, v in spec(arm).items())
        or path(arm).stat().st_size != info["bytes"]
        or len(info["layers"]) != N
        or not info["sha256"]
        or info["sha256"] == info["base"]
    ):
        raise ValueError("Changed grouped deployment")
    for i, s in enumerate(info["layers"]):
        if (
            s["layer"] != i
            or not 0 <= s["relative"] <= 1e-10
            or len(s["order"]) != 64
            or any(
                len(s[k]) != 2 or any(not math.isfinite(v) or v <= 0 for v in s[k])
                for k in ("prior", "after")
            )
        ):
            raise ValueError("Invalid ordering result")
    return info


def checked(arm):
    return verify_info(arm, read(path(arm).with_suffix(".json")))


def layer(gguf, native, q, i, importance, arms, streams):
    import numpy as np

    keys = names(i)
    old = tuple(floats(native[k]) for k in keys)
    gate, up, down = old
    src = [q[k].data for k in keys]
    if any(q[k].tensor_type.name != "Q2_K" for k in keys) or down.shape != (
        HIDDEN,
        WIDTH,
    ):
        raise ValueError("Not a Q2_K parent")
    prior = src[2].reshape(HIDDEN, -1)
    if not np.array_equal(pack(down, importance), prior):
        raise ValueError("Failed byte-exact reproduction of source projection")
    base = error(gguf, prior, np.arange(WIDTH), importance, down)
    vector = np.random.default_rng(SEED + N + i).standard_normal((HIDDEN, 2))
    result = {}
    for k, idx in orders(importance, down, SEED + i).items():
        if k not in arms:
            continue
        new = linked(gate, up, down, idx)
        relative = check_function(old, new, vector)
        target = pack(new[2], importance[idx])
        if k == "blocks":
            blocks = idx[::BLOCK] // BLOCK
            if not np.array_equal(
                target.reshape(HIDDEN, -1, 84)[:, np.argsort(blocks)],
                prior.reshape(HIDDEN, -1, 84),
            ):
                raise ValueError("Intact blocks changed")
        after = error(gguf, target, idx, importance, new[2])
        output = [
            src[0].reshape(WIDTH, -1)[idx],
            src[1].reshape(WIDTH, -1)[idx],
            target,
        ]
        handle = streams[k]
        for key, values in zip(keys, output, strict=True):
            if q[key].n_bytes != values.nbytes:
                raise ValueError("Wrong tensor size")
            handle.seek(q[key].data_offset)
            if handle.write(memoryview(values).cast("B")) != values.nbytes:
                raise ValueError("Short write")
        result[k] = {
            "layer": i,
            "prior": base,
            "after": after,
            "relative": relative,
            "order": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
            "tensors": [hashlib.sha256(v).hexdigest() for v in output],
        }
    return result


def check_reload(gguf, temp, q, summary):
    import numpy as np

    book = table(gguf.GGUFReader(str(temp)))
    expected = {
        key: check
        for row in summary
        for key, check in zip(names(row["layer"]), row["tensors"], strict=True)
    }
    for key, t in book.items():
        if (
            t.data_offset != q[key].data_offset
            or t.data.shape != q[key].data.shape
            or t.tensor_type != q[key].tensor_type
        ):
            raise ValueError("Changed tensor layout")
        if key in expected:
            if hashlib.sha256(t.data).hexdigest() != expected[key]:
                raise ValueError("Changed sorted tensor")
        elif not np.array_equal(t.data, q[key].data):
            raise ValueError("Unexpected tensor changed")


def run():
    from contextlib import ExitStack

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = export.path("aligned")
        donor = b.FOLDER / "BF16.gguf"
        conf = spec("energy")
        if checksum(source) != conf["base"] or checksum(donor) != conf["bf16"]:
            raise ValueError("Changed input models")
        if int(tensors.library().GGMLQuantizationType.Q2_K) != 10:
            raise ValueError("Changed Q2_K enum")
        gguf = tensors.library()
        native = table(gguf.GGUFReader(str(donor)))
        compressed = table(gguf.GGUFReader(str(source)))
        weights = matrix()
        temp = {
            k: path(k).with_suffix(".partial.gguf")
            for k in ARMS
            if not path(k).with_suffix(".json").exists()
        }
        if temp:
            logs = {k: [] for k in temp}
            with ExitStack() as files:
                for dest in temp.values():
                    shutil.copyfile(source, dest)
                streams = {
                    k: files.enter_context(v.open("r+b")) for k, v in temp.items()
                }
                for i in range(N):
                    result = layer(
                        gguf, native, compressed, i, weights[names(i)[2]], temp, streams
                    )
                    for k, entries in logs.items():
                        entries.append(result[k])
                    print("Reordered", i + 1, "of", N, flush=True)
                    write(ROOT / "progress.partial", logs)
            for k, dest in temp.items():
                check_reload(gguf, dest, compressed, logs[k])
                info = {**spec(k), "layers": logs[k], "sha256": checksum(dest)}
                if path(k).exists() and checksum(path(k)) != info["sha256"]:
                    raise ValueError("Conflicting file")
                dest.replace(path(k))
                write(path(k).with_suffix(".json"), verify_info(k, info))
                print("Verified", k, info["bytes"], flush=True)
        for k in ARMS:
            if checked(k)["sha256"] != checksum(path(k)):
                raise ValueError("Damaged output")
        write(ROOT / "completed.json", {k: checked(k)["sha256"] for k in ARMS})


def job():
    from campaign import Work

    return Work(
        "precision-order",
        ROOT / "completed.json",
        ("./run-ffn-order",),
        (export.DONE,),
    )


if __name__ == "__main__":
    run()
