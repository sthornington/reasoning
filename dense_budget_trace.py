"""Measure the deployed wide Dual at the original and earlier positions."""

import os
import subprocess
from pathlib import Path

import dense_fork_pack as pack
import dense_position_capture as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

s, c = pack.s, pack.c
ROOT = pack.ROOT / "allocation"
DONE = ROOT / "captured.json"
RECORD = a.STRIDE + a.native.HIDDEN_BYTES + a.c.trace.STRIDE
STRIDE = a.STRIDE + a.native.HIDDEN_BYTES


def cases():
    ids = a.c.d.inputs()
    indices = a.positions(list(map(len, ids)))
    return [[len(x), *x, *j] for x, j in zip(ids, indices, strict=True)]


def config():
    paths, info = s.files(s.WIDE)
    if paths[0] != a.c.BASE or paths[1] == a.c.TOOL:
        raise ValueError("Wrong parent")
    return {
        "driver": checksum(Path(__file__)),
        "runner": a.sealed()["exe"],
        "original": read(a.SEEN)["digest"],
        "inputs": digest(cases()),
        "parent": info,
        "runtime": s.runtime(),
    }


def split(src, dst, n=768, step=64, width=RECORD, keep=STRIDE):
    if n % step or not 0 < keep < width:
        raise ValueError("Bad replay schedule")
    offsets = {}
    for i in range(n):
        rec = src.read(width)
        if len(rec) != width:
            raise ValueError("Short measurement")
        dst.write(rec[:keep])
        if i % step == 0:
            offsets[i] = rec
    for rec in offsets.values():
        if src.read(width) != rec:
            raise ValueError("Changed coordinates or residuals")
    if src.read(1):
        raise ValueError("Trailing data")


def checked(path=None):
    data = c.load(path or DONE, config())
    trace = DONE.with_suffix(".bin")
    if trace.stat().st_size != 768 * STRIDE or data["sha"] != checksum(trace):
        raise ValueError("Altered measurements")
    return trace


def run():
    if DONE.is_file():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    paths = s.verify(s.WIDE)
    batch = cases()
    batch.extend(batch[::64])
    payload = (
        str(len(batch))
        + "\n"
        + "".join(" ".join(map(str, row)) + "\n" for row in batch)
    )
    log = DONE.with_suffix(".log")
    raw = DONE.with_suffix(".raw")
    tmp = DONE.with_suffix(".tmp")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(a.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as err:
        subprocess.run(
            [a.EXE, *paths, raw, "4"],
            input=payload,
            text=True,
            env=env,
            stderr=err,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes() or paths != s.verify(
        s.WIDE
    ):
        raise ValueError("Changed runtime")
    with raw.open("rb") as src, tmp.open("wb") as dst:
        split(src, dst)
    sha = checksum(tmp)
    tmp.replace(DONE.with_suffix(".bin"))
    c.save(DONE, cfg, {"sha": sha}, checked)
    raw.unlink()
    print("Verified 768 histories, 12 full repeats and the original file", flush=True)


def job():
    from campaign import Work

    return Work(
        "budget-trace",
        DONE,
        (*a.c.d.job().command[:-2], "dense_budget_trace.py"),
        (a.SEEN, pack.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
