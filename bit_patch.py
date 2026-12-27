"""Build reloaded, byte-verified, size-matched GGUF precision interventions."""

import fcntl
import os

import bit_calibrate as b
import bit_export as e
import bit_map as m
import bit_tensors as t
from binding_portable import checksum, recipe
from inquiry import write
from precision_patch import combine, verify_tensors
from skills_probe import digest
from width_study import read

DONE = b.BASE / "patches.json"
UPGRADE = (144 - 84) * 3072 * 9216 // 256


def config(arm):
    if arm not in m.EDITS:
        raise ValueError("Unknown edit")
    parents = read(e.DONE)
    record = m.verified(read(m.MARKER))
    sites = record["selected"][arm]
    base = parents["aligned"]
    size = base["bytes"] + len(sites) * UPGRADE
    if size > b.BUDGET or len(sites) != 4 or len(set(sites)) != 4:
        raise ValueError("Invalid precision budget")
    return {
        **recipe(b.SOURCE, e.path(arm).stem),
        "bf16": base["bf16"],
        "base": base["sha256"],
        "donor": parents["upper"]["sha256"],
        "map": digest(record),
        "bytes": size,
        "upgraded": [f"blk.{i}.ffn_down.weight" for i in sites],
    }


def checked(arm):
    info = read(e.path(arm).with_suffix(".json"))
    if (
        any(info[k] != v for k, v in config(arm).items())
        or info["bytes"] != e.path(arm).stat().st_size
    ):
        raise ValueError("Invalid precision patch")
    return info


def build(arm, models):
    gguf = t.library()
    dest = e.path(arm)
    marker = dest.with_suffix(".json")
    conf = config(arm)
    header, tensors = combine(
        models["aligned"], models["upper"], set(conf["upgraded"]), ("Q2_K",), "Q4_K"
    )
    if not marker.is_file():
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as out:
            out.write(header)
            for tensor in tensors:
                out.write(memoryview(tensor.data).cast("B"))
        if tmp.stat().st_size != conf["bytes"]:
            raise ValueError("Incorrect total storage size")
        verify_tensors(gguf.GGUFReader(str(tmp)), header, tensors)
        new = checksum(tmp)
        if dest.exists() and checksum(dest) != new:
            raise ValueError("Conflicting GGUF file on resume")
        tmp.replace(dest)
        write(marker, {**conf, "sha256": new})
    info = checked(arm)
    verify_tensors(gguf.GGUFReader(str(dest)), header, tensors)
    if checksum(dest) != info["sha256"]:
        raise ValueError("Changed patch file")
    print(arm, info["bytes"], "bytes", flush=True)
    return info


def run():
    with (b.BASE / "patch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_locked()


def run_locked():
    models, _ = t.books()
    result = {arm: build(arm, models) for arm in m.EDITS}
    if len({v["bytes"] for v in result.values()}) != 1:
        raise ValueError("Size mismatch")
    write(DONE, result)


def job():
    from campaign import Work

    return Work(
        "precision-edits",
        DONE,
        (
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--memory=14g",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{os.getcwd()}:/work",
            "-w",
            "/work",
            "--entrypoint",
            "python3",
            os.environ.get("TORCH_IMAGE", "galaxy:26.11"),
            "-u",
            "bit_patch.py",
        ),
        (m.MARKER, e.DONE),
    )


if __name__ == "__main__":
    run()
