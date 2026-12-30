"""Follow both sides of a changed premise through the actual quantized network."""

import os
import subprocess
import sys
from time import monotonic

import dense_trial as trial
import rule_vote_trace as trace
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = trial.d
ROOT = d.ROOT / "path"
CPP = ROOT / "path.cpp"
EXE = ROOT / "path"
THREADS = 5
RESET = "parent-repeat"
ORDER = (d.ORIGINAL, d.PACKED, *d.ARMS[:2], RESET)
POSITIONS = tuple(
    640 + 8 * i + j + k for i in range(4) for j in (0, 32) for k in (0, 1)
) + tuple(range(704, 712))
CHECK = (0, 16)


def source():
    code = d.code()
    for old, new in [
        (
            'check(llama_supports_gpu_offload(), "GPU not linked"); mp.n_gpu_layers = 99;',
            "mp.n_gpu_layers = 0;",
        ),
        (
            "cp.offload_kqv = cp.op_offload = true;",
            "cp.offload_kqv = cp.op_offload = false;",
        ),
    ]:
        if code.count(old) != 1:
            raise ValueError("Changed capture source")
        code = code.replace(old, new)
    return code


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown file")
    return ROOT / (k + ".json")


def binary(k):
    return marker(k).with_suffix(".bin")


def key(k):
    return d.ORIGINAL if k == RESET else k


def config(k):
    marker(k)
    if CPP.read_text() != source():
        raise ValueError("Changed probe")
    return {
        "version": 1,
        "name": k,
        "model": trial.info(key(k))["model"],
        "reader": checksum(EXE),
        "source": checksum(CPP),
        "libraries": [checksum(trace.v.layer_runtime.LIB)]
        + [
            checksum(trace.v.runner.BUILD.BIN / ("lib" + name + ".so"))
            for name in ("ggml", "ggml-cpu", "ggml-base")
        ],
        "cases": d.PIN,
        "sample": list(POSITIONS),
        "repeat": list(CHECK),
        "threads": THREADS,
    }


def inputs():
    all_rows = d.inputs()
    return [all_rows[i] for i in POSITIONS]


def verify(raw):
    size = trace.STRIDE
    if len(raw) != size * (len(POSITIONS) + len(CHECK)):
        raise ValueError("Wrong capture length")
    for j, i in enumerate(CHECK, len(POSITIONS)):
        if raw[i * size : (i + 1) * size] != raw[j * size : (j + 1) * size]:
            raise ValueError("Inconsistent activation repeat")


def checked(k, path=None):
    doc = read(path or marker(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or digest(data) != doc["digest"]
        or data["sha256"] != checksum(binary(k))
        or not 0 < data["seconds"] < 1e6
    ):
        raise ValueError("Invalid path capture")
    verify(binary(k).read_bytes())
    if k == RESET and data["sha256"] != checked(d.ORIGINAL)["sha256"]:
        raise ValueError("Restoration failed")
    return data


def capture(k):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expected CPU-only capture")
    if marker(k).is_file():
        return checked(k)
    if k == d.ORIGINAL:
        ROOT.mkdir(parents=True, exist_ok=True)
        CPP.write_text(source())
        trace.v.runner.BUILD.build(CPP, EXE)
    else:
        checked(ORDER[ORDER.index(k) - 1])
    cfg = config(k)
    path = trial.model(key(k))
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong model")
    ids = inputs()
    ids.extend([ids[i] for i in CHECK])
    payload = (
        str(len(ids))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    linked = subprocess.check_output(["ldd", str(EXE)], text=True, env=env)
    if (
        "libllama.so.1 => " + str(trace.v.layer_runtime.LIB) + " " not in linked
        or "not found" in linked
    ):
        raise ValueError("Wrong runtime")
    tmp = marker(k).with_suffix(".partial")
    start = monotonic()
    print("Starting path", k, flush=True)
    with marker(k).with_suffix(".log").open("wb") as log:
        subprocess.run(
            [EXE, path, "none", tmp, str(THREADS)],
            env=env,
            input=payload,
            text=True,
            stderr=log,
            check=True,
        )
    data = {"sha256": checksum(tmp), "seconds": monotonic() - start}
    if checksum(path) != cfg["model"] or config(k) != cfg:
        raise ValueError("Changed model")
    verify(tmp.read_bytes())
    tmp.replace(binary(k))
    pending = marker(k).with_suffix(".pending")
    write(pending, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, pending)
    pending.replace(marker(k))
    print("Verified path", k, round(data["seconds"], 2), flush=True)
    return data


if __name__ == "__main__":
    for name in sys.argv[1:] or ORDER:
        capture(name)
