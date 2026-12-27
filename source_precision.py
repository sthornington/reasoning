"""Prepare full down-projection replacements with unchanged channel order."""

import fcntl
import hashlib

import trained_order as t
from binding_portable import checksum
from inquiry import write
from width_study import read

f = t.f
BASE = t.BASE / "precision"
DONE = BASE / "choices.json"
ENC = {"high": (12, 144), "low": (10, 84)}
BYTES = f.HIDDEN * f.PAD // 256


def path(kind, i):
    return BASE / f"{kind}-{i}.bin"


def spec():
    return {
        **t.spec(),
        "sorted": t.checked("energy")["sha256"],
        "encodings": {k: list(v) for k, v in ENC.items()},
    }


def checked():
    data = read(DONE)
    if (
        data["spec"] != spec()
        or len(data["files"]) != f.N
        or any(
            set(layer) != set(ENC)
            or any(path(k, i).stat().st_size != n * BYTES for k, (_, n) in ENC.items())
            for i, layer in enumerate(data["files"])
        )
    ):
        raise ValueError("Incomplete encodings")
    return data


def build():
    import numpy as np
    import torch

    g = f.o.tensors.library()
    info = spec()
    if (
        checksum(t.ORIGINAL) != info["base"]
        or checksum(t.path("energy")) != info["sorted"]
    ):
        raise ValueError("Unmatched parent")
    book = f.o.table(g.GGUFReader(str(t.ORIGINAL)))
    ids = torch.load(f.LINEAGE, weights_only=True).numpy()
    calibration = f.verified("pad")["layers"]
    energy = t.checked("energy")["layers"]
    files = []
    for i in range(f.N):
        loc = f.GRAMS / f"{i}.pt"
        if checksum(loc) != calibration[i]["calibration"]:
            raise ValueError("Changed original calibration")
        influence = (
            torch.load(loc, weights_only=True, mmap=True).numpy().diagonal()[ids[i]]
        )
        idx = t.orders(influence, i)["energy"]
        if hashlib.sha256(idx.tobytes()).hexdigest() != energy[i]["order"]:
            raise ValueError("Different permutation")
        a = book[f.o.names(i)[2]]
        x = g.dequantize(a.data.reshape(f.HIDDEN, -1), a.tensor_type)
        target = np.ascontiguousarray(np.pad(x[:, idx], ((0, 0), (0, f.EXTRA))))
        rec = {}
        for key, (tp, size) in ENC.items():
            fmt = g.GGMLQuantizationType(tp)
            if fmt.name != ("Q4_K" if key == "high" else "Q2_K") or g.GGML_QUANT_SIZES[
                fmt
            ] != (256, size):
                raise ValueError("Unknown layout")
            raw = f.pack(target, kind=tp)
            value = g.dequantize(raw, fmt)
            if np.any(value[:, f.WIDTH :]) or not np.isfinite(value).all():
                raise ValueError("Nonzero padding or invalid reconstruction")
            error = np.mean(
                (value[:, : f.WIDTH] - target[:, : f.WIDTH]) ** 2, axis=0, dtype="f8"
            )
            file = path(key, i)
            tmp = file.with_suffix(".partial")
            raw.tofile(tmp)
            sha = hashlib.sha256(raw).hexdigest()
            if checksum(tmp) != sha:
                raise ValueError("Storage check failed")
            tmp.replace(file)
            rec[key] = {"sha": sha, "error": float(error @ influence[idx])}
        files.append(rec)
        print("Verified replacement pair", i + 1, flush=True)
    write(DONE, {"spec": info, "files": files})


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True, parents=True)
    with (BASE / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not DONE.is_file():
            build()
        checked()
