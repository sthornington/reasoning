"""Build the verified local Linux AArch64 package without shipping any training inputs."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_three_action_local as local
import dense_three_lexicon_alphabet as family
from binding_portable import checksum
from width_study import read

v = family.v
t, n = v.t, v.n
LIBRARY = Path(".local/llama.cpp")
SCRIPT = Path(__file__)
ROOT = v.ROOT / "independent"
LIBS = ("libggml-base.so.1", "libggml-cpu.so.1", "libllama.so.1")
CPU_REGISTRY = "libggml.so.1"
SRC = [
    LIBRARY / "ggml" / "src" / ("ggml-backend-" + name + ".cpp")
    for name in ("dl", "reg")
]
LOCAL = Path(local.__file__)
TARGET = Path(".local") / "standalone-actions"


def marker(d):
    if d not in v.DEPTHS:
        raise ValueError("Unknown export depth")
    return ROOT / f"cpu-{d}.json"


def runtime():
    libs = {name: LIBRARY / "build" / "bin" / name for name in LIBS}
    libs["libllama.so.1"] = Path(".local/per-layer") / "libllama.so.1"
    return {
        **libs,
        "LICENSE": LIBRARY / "LICENSE",
        "run.py": LOCAL,
        "inference": family.lib.native.EXE,
    }


def prepare(out):
    for name, path in runtime().items():
        shutil.copy(path, out / name)
    # The original registry also loads the GPU backend. Compile just the CPU registration.
    subprocess.run(
        [
            "c++",
            "-std=gnu++17",
            "-O3",
            "-fPIC",
            "-DNDEBUG",
            "-shared",
            "-fvisibility=hidden",
            "-DGGML_BACKEND_SHARED",
            "-DGGML_BUILD",
            "-DGGML_SHARED",
            "-DGGML_SCHED_MAX_COPIES=4",
            "-DGGML_USE_CPU",
            "-Dggml_EXPORTS",
            "-I" + str(LIBRARY / "ggml" / "include"),
            *SRC,
            "-ldl",
            out / "libggml-cpu.so.1",
            out / "libggml-base.so.1",
            "-Wl,-soname," + CPU_REGISTRY,
            "-Wl,-rpath,$ORIGIN",
            "-o",
            out / CPU_REGISTRY,
        ],
        check=True,
    )


def environment(out):
    return {
        "PATH": os.defpath,
        "LD_LIBRARY_PATH": str(out.resolve()),
        "CUDA_VISIBLE_DEVICES": "",
        "LANG": "C.UTF-8",
    }


def verify_runtime(out):
    result = subprocess.check_output(
        ["ldd", out / "inference"], env=environment(out), text=True
    )
    if "not found" in result or "cuda" in result.lower() or "cublas" in result.lower():
        raise ValueError("Unexpected runtime dependency")
    resolved = {}
    for line in result.splitlines():
        if "=>" not in line:
            continue
        lib, target = line.split("=>", 1)
        if lib.strip().startswith(("libggml", "libllama")):
            resolved[lib.strip()] = Path(target.split(" (0x")[0].strip()).resolve()
    if resolved != {key: (out / key).resolve() for key in (*LIBS, CPU_REGISTRY)}:
        raise ValueError("A library was loaded outside the bundle")


def config(d):
    return {
        "code": checksum(SCRIPT),
        "inputs": [checksum(path) for path in [*SRC, *runtime().values()]],
        "pilot": [read(v.marker(v.CPU, d, i))["digest"] for i in range(len(v.ORDER))],
        "depth": d,
    }


def verify_inference(out, expected):
    values = [{"system": s, "user": q} for s, q in v.sample(v.CPU)[0]]
    feed = "".join(json.dumps(row) + "\n" for row in values)
    response = subprocess.run(
        [sys.executable, "-I", "-B", "run.py"],
        input=feed,
        cwd=out,
        env=environment(out),
        text=True,
        check=True,
        capture_output=True,
    )
    records = [json.loads(line) for line in response.stdout.splitlines()]
    if len(records) != len(expected) or any(
        row["action"] != t.f.c.orig.act(scores)[0] or tuple(row["scores"]) != scores
        for row, scores in zip(records, expected, strict=True)
    ):
        raise ValueError("Independent package changed at least one action or score")
    return len(records)


def checked(d, file=None):
    result = n.STORE.load(file or marker(d), config(d))
    ref = v.validate(v.CPU, d)[1][0]
    if (
        result["weights"] != ref["bytes"] + n.HEAD
        or not 0 < result["software"] < 25 * 1024**2
        or result["identical"] != len(v.sample(v.CPU)[0])
    ):
        raise ValueError("Unexpected standalone sizes or actions")
    return result


def run(d, keep=False):
    mark = marker(d)
    if not keep and mark.exists():
        return checked(d)
    info, _, _, _, expected = v.validate(v.CPU, d)[1]
    cfg = config(d)
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        out = Path(tmp)
        prepare(out)
        verify_runtime(out)
        software = sum(path.stat().st_size for path in out.iterdir())
        with (
            t.z.export.engine().active(v.a.h.MODEL) as files,
            family.lex.opened(files, d, family.KEY) as (paths, desc, _),
        ):
            if desc != info:
                raise ValueError("Different exported model")
            for name, path in zip(("body.gguf", "adapter.gguf"), paths, strict=True):
                shutil.copyfile(path, out / name)
        shutil.copyfile(t.f.head(d, t.f.POOL), out / "action.head")
        if (
            checksum(out / "body.gguf") != info["model"]
            or checksum(out / "adapter.gguf") != info["adapter"]
            or checksum(out / "action.head") != cfg_head(d)
        ):
            raise ValueError("Changed model in package")
        weights = sum(path.stat().st_size for path in out.iterdir()) - software
        print("Verifying local package", d, weights, software, flush=True)
        data = {
            "weights": weights,
            "software": software,
            "identical": verify_inference(out, expected),
        }
        if mark.exists():
            if data != checked(d):
                raise ValueError("Changed package results")
        else:
            mark.parent.mkdir(exist_ok=True, parents=True)
            n.STORE.save(mark, cfg, data, lambda f: checked(d, f))
        if keep:
            target = TARGET / str(d)
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            with TemporaryDirectory(dir=target.parent) as folder:
                staged = Path(folder) / "verified"
                shutil.copytree(out, staged)
                if any(
                    checksum(path) != checksum(staged / path.name)
                    for path in out.iterdir()
                ):
                    raise ValueError("Copy failed")
                verify_runtime(staged)
                staged.rename(target)
            print("Saved CPU package", target, flush=True)
        return data


def cfg_head(d):
    return read(v.marker(v.CPU, d, 1))["config"]["head"]


if __name__ == "__main__":
    from route_revision import report_identifiers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth", type=int, choices=v.DEPTHS)
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Save a verified copy under .local/standalone-actions/<depth>",
    )
    args = parser.parse_args()
    with report_identifiers():
        print("Verified", run(args.depth, args.keep))
