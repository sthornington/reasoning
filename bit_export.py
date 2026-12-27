"""Build the calibrated low-precision controls and a Q4_K donor locally."""

import fcntl
import os
import subprocess
import tempfile
from pathlib import Path

import bit_calibrate as b
import portable_reasoning as pr
from binding_portable import BINS, checksum, recipe
from inquiry import write
from width_study import read

ARMS = (*b.KINDS, "upper")
QUANTIZER = BINS / "llama-quantize"
DONE = b.BASE / "built.json"


def path(arm):
    return b.FOLDER / f"budget-{arm}.gguf"


def config(arm):
    if arm not in ARMS:
        raise ValueError("Unexpected precision")
    fmt = "Q4_K" if arm == "upper" else "Q2_K"
    return {
        **recipe(b.SOURCE, path(arm).stem),
        "bf16": pr.export_info(b.SOURCE, "BF16")["sha256"],
        "importance": b.checked()["files"][
            "shuffled" if arm == "shuffled" else "aligned"
        ],
        "quantizer": checksum(QUANTIZER),
        "linear": fmt,
        "embedding": "Q4_K",
    }


def validate(arm):
    p = path(arm)
    info = pr.export_info(b.SOURCE, p.stem)
    if (
        any(info[k] != v for k, v in config(arm).items())
        or info["bytes"] != p.stat().st_size
        or info["sha256"] != checksum(p)
        or ((info["bytes"] > b.BUDGET) != (arm == "upper"))
    ):
        raise ValueError("Invalid precision export")
    return info


def build(arm):
    conf = config(arm)
    dest = path(arm)
    marker = dest.with_suffix(".json")
    tmp = dest.with_suffix(".partial.gguf")
    if not marker.is_file():
        with tempfile.TemporaryDirectory(dir=b.BASE) as d:
            matrix = Path(d) / "weights.dat"
            os.link(b.matrix("shuffled" if arm == "shuffled" else "aligned"), matrix)
            if checksum(matrix) != conf["importance"]:
                raise ValueError("Changed importance")
            with (b.BASE / f"{arm}.log").open("wb") as log:
                subprocess.run(
                    [
                        QUANTIZER,
                        "--imatrix",
                        matrix,
                        "--tensor-type",
                        r"blk\..*\.weight=" + conf["linear"].replace("Q", "q"),
                        "--token-embedding-type",
                        "q4_K",
                        b.FOLDER / "BF16.gguf",
                        tmp,
                        conf["linear"],
                        "4",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        with tmp.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Bad GGUF")
        info = {**conf, "bytes": tmp.stat().st_size, "sha256": checksum(tmp)}
        if dest.exists() and checksum(dest) != info["sha256"]:
            raise ValueError("Conflicting GGUF")
        tmp.replace(dest)
        write(marker, info)
    info = validate(arm)
    print(arm, info["bytes"], flush=True)
    return info


def run():
    with (b.BASE / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if checksum(b.FOLDER / "BF16.gguf") != config("aligned")["bf16"]:
            raise ValueError("Invalid calibration source")
        models = {k: build(k) for k in ARMS}
        if models["aligned"]["bytes"] != models["shuffled"]["bytes"] or len(
            {m["sha256"] for m in models.values()}
        ) != len(ARMS):
            raise ValueError("Invalid precision controls")
        if DONE.exists() and read(DONE) != models:
            raise ValueError("Changed calibration exports")
        write(DONE, models)


def job():
    from campaign import Work

    return Work(
        "precision-build",
        DONE,
        ("nice", "-n", "12", "python3", "-u", "bit_export.py"),
        (b.MARKER, b.FOLDER / "BF16.json"),
    )


if __name__ == "__main__":
    run()
