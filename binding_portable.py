"""Exercise the exported attention edit in a standalone GGUF runtime on the GB10."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from binding import ROOT, TESTS, export, protocol, questions, source
from binding_joint import OUT as JOINT
from binding_joint import questions as bookings
from evaluate_gguf import check_template
from inquiry import cases, measure, write
from loop_tasks import one_token, puzzles
from mac_core import server
from skills_probe import LAB, digest
from subtraction import EVAL, tasks
from training_sets import sets
from width_eval import evaluate_exact
from width_study import SEEDS, read

BASE = ROOT / "portable"
BINS = Path(".local/llama.cpp/build/bin")
FORMATS = ("BF16", "Q4_K_M", "Q6_K")
SMALL_FORMATS = ("Q3_K_M", "Q2_K")
SLOTS = 16


def variants(seed):
    return source(seed), export(seed, "guard")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native_identity(path):
    """Reproduce the model's named-parameter fingerprint without another GPU load."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 16 * 1024**2:
            raise ValueError("Unexpected safetensors header")
        data = json.loads(stream.read(length))
        data.pop("__metadata__", None)
        for name, record in sorted(data.items()):
            left, right = record["data_offsets"]
            if not 0 <= left < right or record["dtype"] != "BF16":
                raise ValueError("Unexpected tensor layout")
            h.update(name.encode())
            stream.seek(length + 8 + left)
            size = right - left
            while size:
                chunk = stream.read(min(1024**2, size))
                if not chunk:
                    raise ValueError("Truncated checkpoint")
                h.update(chunk)
                size -= len(chunk)
    return h.hexdigest()


def recipe(name, fmt):
    info = read(LAB / name / "export.json")
    return {"source": info["digest"], "parameters": info["parameters"], "format": fmt}


def weights(name, fmt):
    """Keep conversions private. A running or interrupted conversion cannot pass as complete."""
    if fmt not in (*FORMATS, *SMALL_FORMATS):
        raise ValueError("Unknown portable type")
    folder = LAB / name / "portable"
    folder.mkdir(exist_ok=True)
    target = folder / (fmt + ".gguf")
    marker = target.with_suffix(".json")
    rec = recipe(name, fmt)
    if marker.is_file():
        meta = read(marker)
        if (
            any(meta[k] != v for k, v in rec.items())
            or checksum(target) != meta["sha256"]
        ):
            raise RuntimeError("GGUF identity mismatch")
        return target, meta
    tmp = folder / (fmt + ".partial.gguf")
    if fmt == "BF16":
        original = LAB / name / "model"
        if (original / "model.safetensors").stat().st_size != read(
            LAB / name / "export.json"
        )["bytes"]:
            raise ValueError("Unexpected native checkpoint size")
        if native_identity(original / "model.safetensors") != rec["source"]:
            raise RuntimeError("Native checkpoint identity mismatch")
        cmd = ["./convert-core", original, "--outtype", "bf16", "--outfile", tmp]
    else:
        base, bmeta = weights(name, "BF16")
        rec["bf16"] = bmeta["sha256"]
        cmd = [BINS / "llama-quantize", base, tmp, fmt, "6"]
    subprocess.run(cmd, check=True)
    with tmp.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Bad GGUF magic")
    meta = {**rec, "bytes": tmp.stat().st_size, "sha256": checksum(tmp)}
    tmp.replace(target)
    write(marker, meta)
    return target, meta


def buffers(text):
    sizes = {}
    for kind, mb in re.findall(
        r"CUDA0\s+(model|compute|KV) buffer size\s*=\s*([0-9.]+) MiB", text
    ):
        sizes[kind] = float(mb)
    return sizes


def study():
    return digest(
        (
            SLOTS,
            [protocol(tag) for tag in TESTS],
            bookings(),
            [tasks(tag) for tag in EVAL],
            puzzles("fresh"),
            sets()["dev"],
            cases("dev"),
        )
    )


def run(name, fmt):
    model, info = weights(name, fmt)
    out = BASE / name / fmt
    identity = {**info, "study": study()}
    pinned = out / "model.json"
    if pinned.is_file() and read(pinned) != identity:
        raise RuntimeError("GGUF study changed")
    write(pinned, identity)
    logfile = out / "server.log"
    with (
        logfile.open("w") as log,
        server(
            model, str(BINS / "llama-server"), slots=SLOTS, log=log, show_buffers=True
        ) as engine,
    ):
        check_template(engine)
        one_token(engine, "fresh", out / "fresh.json", cuda_peak=False)
        for tag in TESTS:
            evaluate_exact(engine, questions(tag), out / (tag + ".json"))
        evaluate_exact(engine, bookings(), out / "bookings.json")
        for tag in EVAL:
            evaluate_exact(engine, tasks(tag), out / ("hike-" + tag + ".json"))
        evaluate_exact(engine, sets()["dev"], out / "previous.json")
        measure(engine, cases("dev"), out / "decisions.json")
    usage = buffers(logfile.read_text(errors="replace"))
    if checksum(model) != info["sha256"]:
        raise RuntimeError("GGUF changed")
    print("Portable", name, fmt, info["bytes"], usage, flush=True)
    write(out / "complete.json", {**identity, "buffers": usage})


def jobs(seed, formats=FORMATS):
    from campaign import Work

    for fmt in formats:
        for name in variants(seed):
            needs = (JOINT / name / "complete.json",)
            if fmt != "BF16":
                needs += (BASE / name / "BF16/complete.json",)
            yield Work(
                "portable-" + name + "-" + fmt,
                BASE / name / fmt / "complete.json",
                (
                    "flock",
                    ".local/gpu.lock",
                    "python3",
                    "-u",
                    "memory_watch.py",
                    "binding_portable.py",
                    name,
                    fmt,
                ),
                needs,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[name for seed in SEEDS for name in variants(seed)])
    p.add_argument("format", choices=FORMATS)
    a = p.parse_args()
    run(a.name, a.format)
