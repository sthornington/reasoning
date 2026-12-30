"""Separate errors from reading and emitting tokens with a tied table."""

import os
import subprocess
import sys
from time import monotonic

import rule_vote_bits as v
import rule_vote_wait as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

cpu = w.v
native = w.d.f
ORDER = (v.PARENT, v.GUIDED, v.FFN, v.TABLE, v.SHUFFLE, v.reset)
ROOT = v.ROOT / "probe"
THREADS = 5


def samples():
    # One subject and wording per held station. Keep all three readings.
    answered = w.tr.cross.inputs()[216:]
    pending = w.inputs()[108:]
    rows = []
    for j in range(12):
        for d in range(3):
            _, _, tokens, y = answered[18 * j + 9 * ((j // 3) % 2) + 3 * d + j % 3]
            rows.append([tokens, y])
    for j in range(12):
        rows.append(pending[(j // 2) * 18 + (j if j % 2 == 0 else 12 + j // 2)])
    if (
        len({tuple(x) for x, y in rows}) != 48
        or [y for x, y in rows[36:]] != [19267, 1488] * 6
    ):
        raise ValueError("Unbalanced samples")
    return rows


def files(k):
    if k not in ORDER:
        raise ValueError("Unregistered arm")
    if k in (v.PARENT, v.reset):
        return v.s.model(v.PARENT), v.s.path(v.PARENT)
    return v.model(k), v.path(k)


def marker(k):
    files(k)
    return ROOT / (k + ".json")


def config(k):
    info = (
        v.s.records()["files"][v.PARENT]
        if k in (v.PARENT, v.reset)
        else v.records()["files"][k]
    )
    return {
        "version": 1,
        "arm": k,
        "model": info["model"],
        "adapter": info["sha256"],
        "samples": digest(samples()),
        "threads": THREADS,
        "source": checksum(cpu.SOURCE),
        "binary": checksum(cpu.EXE),
        "runtime": checksum(cpu.layer_runtime.LIB),
        "libs": [
            checksum(cpu.runner.BUILD.BIN / ("lib" + key + ".so"))
            for key in ("ggml", "ggml-cpu", "ggml-base")
        ],
    }


def observations(k):
    with marker(k).with_suffix(".bin").open("rb") as f:
        values = [
            native.CAPTURE.unpack(f.read(native.CAPTURE.size))[-4:] for _ in samples()
        ]
        if f.read(1):
            raise ValueError("Trailing observation")
    for x in values:
        native.winner(x)
    return values


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    raw = marker(k).with_suffix(".bin")
    if (
        doc["config"] != config(k)
        or doc["digest"] != digest(data)
        or data["sha256"] != checksum(raw)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Different weights or trace")
    if k == v.reset:
        checked(v.PARENT)
        if checksum(raw) != checksum(marker(v.PARENT).with_suffix(".bin")):
            raise ValueError("Restoration changed CPU activations")
    return observations(k)


def run(k):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU only")
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)

    def verify():
        if tuple(map(checksum, files(k))) != (
            cfg["model"],
            cfg["adapter"],
        ) or cfg != config(k):
            raise ValueError("Unexpected deployment")

    verify()
    rows = samples()
    payload = (
        "\n".join(
            [str(len(rows)), *(" ".join(map(str, [len(x), *x])) for x, y in rows)]
        )
        + "\n"
    )
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(cpu.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    linked = subprocess.check_output(["ldd", str(cpu.EXE)], text=True, env=env)
    if (
        "libllama.so.1 => " + str(cpu.layer_runtime.LIB) + " " not in linked
        or "not found" in linked
    ):
        raise ValueError("Different runtime")
    print("Measuring", k, flush=True)
    raw = dest.with_suffix(".partial")
    start = monotonic()
    with dest.with_suffix(".log").open("w") as log:
        subprocess.run(
            [cpu.EXE, *files(k), raw, str(THREADS)],
            input=payload,
            text=True,
            stderr=log,
            env=env,
            check=True,
        )
    data = {"seconds": monotonic() - start, "sha256": checksum(raw)}
    verify()
    raw.replace(dest.with_suffix(".bin"))
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    values = checked(k, tmp)
    tmp.replace(dest)
    print("Verified CPU", k, data["seconds"], flush=True)
    return values


if __name__ == "__main__":
    for key in sys.argv[1:] or ORDER:
        run(key)
