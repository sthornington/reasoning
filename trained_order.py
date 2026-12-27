"""Compress a skill after distillation, holding trained Q4 attention fixed."""

import fcntl
import hashlib
import math
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy

import ffn_residual as f
import selective_deploy as d
from binding_portable import checksum
from inquiry import write
from skills_probe import LAB
from width_study import read

PARENT = "selective-core-full"
SOURCE = d.edit.name(*d.ROLES[PARENT])
FOLDER = LAB / SOURCE / "portable"
ORIGINAL = FOLDER / (d.FMT + ".gguf")
BASE = f.ROOT / "distilled"
DONE = BASE / "complete.json"
ARMS = {
    "plain": "Original order",
    "blocks": "Whole blocks",
    "energy": "Activation energy",
}
KEYS = {"distilled-" + k: k for k in ARMS}
SEED = 829165


def path(arm):
    if arm not in ARMS:
        raise ValueError("Unknown trained order")
    return FOLDER / ("distilled-" + arm + ".gguf")


_source = ContextVar("trained_source", default=None)


@contextmanager
def source_snapshot():
    """Reuse the shared ancestor during one verification, then verify it again."""
    if _source.get() is not None:
        yield
        return
    snapshot = {}
    token = _source.set(snapshot)
    try:
        yield
        if snapshot and verified_source() != snapshot:
            raise ValueError("Trained source changed during verification")
    finally:
        _source.reset(token)


def spec():
    snapshot = _source.get()
    if snapshot is None:
        return verified_source()
    if not snapshot:
        snapshot.update(verified_source())
    return deepcopy(snapshot)


def verified_source():
    base = d.config(*d.ROLES[PARENT])["weights"]
    padded = f.verified("pad")
    if (
        base["parameters"] != padded["source_parameters"]
        or base["bytes"] != f.spec()["bytes"] + 285143040
    ):
        raise ValueError("Changed trained source")
    return {
        "source": base["source"],
        "base": base["sha256"],
        "pad": padded["sha256"],
        "lineage": padded["lineage"],
        "calibration": padded["calibration"],
        "library": padded["library"],
        "parameters": padded["parameters"],
        "bytes": padded["bytes"],
        "seed": SEED,
        "version": 1,
    }


def orders(importance, layer_id):
    import numpy as np

    n = len(importance)
    if (
        n < 512
        or not np.isfinite(importance).all()
        or importance.min() < 0
        or not importance.max() > 0
    ):
        raise ValueError("Missing channel activity")
    plain = np.arange(n)
    end = n // 256 * 256
    blocks = plain.copy()
    rng = np.random.default_rng(SEED + layer_id)
    blocks[:end] = rng.permutation(plain[:end].reshape(-1, 256), axis=0).ravel()
    return {
        "plain": plain,
        "blocks": blocks,
        "energy": np.argsort(-importance, kind="stable"),
    }


def checked(arm):
    meta = read(path(arm).with_suffix(".json"))
    if (
        any(meta[k] != v for k, v in spec().items())
        or path(arm).stat().st_size != meta["bytes"]
        or meta["format"] != path(arm).stem
        or not meta["sha256"]
        or len(meta["layers"]) != f.N
        or read(DONE)[arm] != meta["sha256"]
    ):
        raise ValueError("Unverified channel order")
    for i, x in enumerate(meta["layers"]):
        if x["layer"] != i or len(x["tensors"]) != 3 or not 0 < x["error"] < math.inf:
            raise ValueError("Invalid layer log")
    return meta


def layer(g, i, book, ref, pad, ids, calib, streams, offsets):
    import numpy as np
    import torch

    keys = f.o.names(i)
    if any(not np.array_equal(book[k].data, ref[k].data) for k in keys):
        raise ValueError("Feed-forward weights changed during training")
    file = f.GRAMS / f"{i}.pt"
    if checksum(file) != calib["calibration"]:
        raise ValueError("Different calibration")
    gram = torch.load(file, mmap=True, weights_only=True).numpy()
    importance = gram.diagonal()[ids]
    down = book[keys[2]]
    old = g.dequantize(down.data.reshape(f.HIDDEN, -1), down.tensor_type)
    packed = pad[keys[2]].data.reshape(f.HIDDEN, -1)
    if packed.shape != (f.HIDDEN, f.PAD // 256 * f.BLOCK_BYTES):
        raise ValueError("Invalid padding")
    decoded = g.dequantize(packed, g.GGMLQuantizationType.Q3_K)
    result = {}
    for arm, order in orders(importance, i).items():
        inv = order.argsort()
        if not np.array_equal(old[:, order][:, inv], old):
            raise ValueError("Failed inverse on down projection")
        hashes = []
        for key in keys[:2]:
            raw = book[key].data.reshape(f.WIDTH, -1)
            add = pad[key].data.reshape(f.PAD, -1)[f.WIDTH :]
            data = np.concatenate((raw[order], add))
            if not np.array_equal(data[inv], raw):
                raise ValueError("Failed row inverse")
            f.write_at(streams[arm], offsets, key, data)
            hashes.append(hashlib.sha256(data).hexdigest())
        if arm == "energy":
            new = f.pack(
                np.ascontiguousarray(np.pad(old[:, order], ((0, 0), (0, f.EXTRA))))
            )
        elif arm == "blocks":
            pieces = packed.reshape(f.HIDDEN, -1, f.BLOCK_BYTES)
            new = np.ascontiguousarray(pieces[:, order[::256] // 256]).reshape(
                packed.shape
            )
        else:
            new = packed
        values = g.dequantize(new, g.GGMLQuantizationType.Q3_K)
        if np.any(values[:, f.WIDTH :]) or not np.isfinite(values).all():
            raise ValueError("Non-zero spare slots")
        if arm != "energy" and not np.array_equal(
            values[:, inv], decoded[:, : f.WIDTH]
        ):
            raise ValueError("Intact blocks changed decoded values")
        errors = np.mean(np.square(old - values[:, inv]), axis=0, dtype="f8")
        f.write_at(streams[arm], offsets, keys[2], new)
        hashes.append(hashlib.sha256(new).hexdigest())
        result[arm] = {
            "layer": i,
            "tensors": hashes,
            "error": float(errors @ importance),
            "order": hashlib.sha256(order.tobytes()).hexdigest(),
        }
    if result["plain"]["error"] != result["blocks"]["error"]:
        raise ValueError("Block control mismatch")
    return result


def build():
    import numpy as np
    import torch

    meta = spec()
    g = f.o.tensors.library()
    if (
        checksum(ORIGINAL) != meta["base"]
        or checksum(f.path("pad")) != meta["pad"]
        or checksum(f.PARENT) != f.spec()["base"]
    ):
        raise ValueError("Different source file")
    indices = torch.load(f.LINEAGE, weights_only=True).numpy()
    if (
        indices.shape != (f.N, f.WIDTH)
        or indices.min() < 0
        or indices.max() >= 9216
        or np.any(np.diff(indices, axis=1) <= 0)
    ):
        raise ValueError("Incorrect channel ancestry")
    source = g.GGUFReader(str(ORIGINAL))
    book = f.o.table(source)
    ref = f.o.table(g.GGUFReader(str(f.PARENT)))
    pad = f.o.table(g.GGUFReader(str(f.path("pad"))))
    calib = f.verified("pad")["layers"]
    header, offsets = f.directory(source)
    changed = {k for i in range(f.N) for k in f.o.names(i)}
    temp = {k: path(k).with_suffix(".partial") for k in ARMS}
    logs = {k: [] for k in ARMS}
    with ExitStack() as files:
        streams = {k: files.enter_context(file.open("wb")) for k, file in temp.items()}
        for out in streams.values():
            out.write(header)
            for key, x in book.items():
                if key not in changed:
                    f.write_at(out, offsets, key, x.data)
        for i in range(f.N):
            result = layer(g, i, book, ref, pad, indices[i], calib[i], streams, offsets)
            for k in ARMS:
                logs[k].append(result[k])
            print("Verified linked order", i + 1, "of", f.N, flush=True)
    completed = {}
    for arm, file in temp.items():
        f.reload(g, header, book, file, logs[arm])
        sha = checksum(file)
        if file.stat().st_size != meta["bytes"] or (
            path(arm).exists() and checksum(path(arm)) != sha
        ):
            raise ValueError("Changed compressed model")
        file.replace(path(arm))
        write(
            path(arm).with_suffix(".json"),
            {**meta, "format": path(arm).stem, "sha256": sha, "layers": logs[arm]},
        )
        completed[arm] = sha
    if len(set(completed.values())) != len(ARMS) or checksum(ORIGINAL) != meta["base"]:
        raise ValueError("Failed source or variant check")
    write(DONE, completed)


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True, parents=True)
    with (BASE / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.is_file():
            build()
        for k in ARMS:
            if checksum(path(k)) != checked(k)["sha256"]:
                raise ValueError("Wrong reload")
            print("Verified", k, checked(k)["bytes"], flush=True)
