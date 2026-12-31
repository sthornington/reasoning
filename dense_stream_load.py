"""Smoke-test independent native CPU inference for each residual axis edit."""

import os
import subprocess
from pathlib import Path

import dense_stream_export as pack
from binding_portable import checksum
from width_study import read

c = pack.c
BUILD = c.trace.gpu.v.runner.BUILD
CPP = Path("dense_stream_load.cpp")
EXE = pack.ROOT / "load"
DONE = pack.ROOT / "loaded.json"


def config():
    return {
        "source": checksum(CPP),
        "driver": checksum(Path(__file__)),
        "binary": checksum(EXE),
        "deployments": read(pack.DONE)["digest"],
        "runtime": [
            checksum(BUILD.BIN / name)
            for name in (
                "libllama.so",
                "libggml.so",
                "libggml-base.so",
                "libggml-cpu.so",
            )
        ],
    }


def checked(path=DONE):
    data = c.load(path, config())
    if data != {
        k: [pack.FULL if k == pack.BASE else pack.WIDTH, 131072]
        for k in pack.ORDER[:-1]
    }:
        raise ValueError("Unverified vocabulary")
    return data


def run():
    if DONE.is_file():
        return checked()
    BUILD.build(CPP, EXE)
    cfg = config()
    results = {}
    for k in pack.ORDER[:-1]:
        pack.verify(k)
        width = pack.FULL if k == pack.BASE else pack.WIDTH
        count = pack.PARAMS if k == pack.BASE else pack.SMALL
        count -= 16 * 4 * (8448 + width)
        result = subprocess.run(
            [EXE, *pack.paths(k), str(width), str(count)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            text=True,
            errors="replace",
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise ValueError("CPU loading failed " + result.stderr[-650:])
        results[k] = list(map(int, result.stdout.split()))
        print("Verified finite vocabulary scores", k, width, flush=True)
    c.save(DONE, cfg, results, checked)


def job():
    from campaign import Work

    return Work(
        "stream-load",
        DONE,
        (
            "flock",
            ".local/action-fit.lock",
            ".local/research-tools/bin/python",
            "-u",
            "dense_stream_load.py",
        ),
        (pack.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
