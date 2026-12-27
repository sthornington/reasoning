"""Compare the first narrowed model and the matching full-width training run in Q4."""

import argparse
import fcntl
import hashlib
import json
import os

import portable_reasoning as pr
from binding_portable import weights
from inquiry import write
from reasoning_guard import ORIGINALS
from skills_probe import LAB
from width_study import read

WIDTHS = {"core": 8352, "wide": 9216}
NAMES = {"core": "First 3.22B export", "wide": "Matched 3.43B training"}
FMT = "Q4_K_M"


def source(role):
    return LAB.parent / ("p" + str(WIDTHS[role]))


def name(role):
    if role not in WIDTHS:
        raise ValueError("Unknown training run")
    return "paired_width_" + role


def candidates():
    return {name(k): v for k, v in NAMES.items()}


def check_settings():
    selected = []
    for role, width in WIDTHS.items():
        settings = read(source(role) / "settings.json")
        if (
            settings["width"] != width
            or read(source(role) / "selected.json") != {"scale": 1.0}
            or 1.0 not in settings["scales"]
        ):
            raise ValueError("Different width or training scale")
        selected.append(
            {
                k: v
                for k, v in settings.items()
                if k not in ("width", "out", "scales", "full_control")
            }
        )
    if selected[0] != selected[1]:
        raise ValueError("Unmatched training")
    return selected[0]


def identities(file):
    """Link the backbone fingerprint to the full serialized parameter names."""
    full = hashlib.sha256()
    bare = hashlib.sha256()
    with file.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length < 2**22:
            raise ValueError("Invalid tensor index")
        table = json.loads(stream.read(length))
        table.pop("__metadata__", None)
        start = 0
        for key, value in sorted(table.items()):
            lo, hi = value["data_offsets"]
            if (
                not key.startswith("model.")
                or value["dtype"] != "BF16"
                or lo != start
                or hi <= lo
            ):
                raise ValueError("Unexpected tensor layout")
            full.update(key.encode())
            bare.update(key[6:].encode())
            size = hi - lo
            while size:
                chunk = stream.read(min(1024 * 1024, size))
                if not chunk:
                    raise ValueError("Truncated file")
                full.update(chunk)
                bare.update(chunk)
                size -= len(chunk)
            start = hi
        if stream.read(1):
            raise ValueError("Trailing data")
    return (start // 2, bare.hexdigest()), full.hexdigest()


def prepare(role):
    folder = LAB / name(role)
    folder.mkdir(exist_ok=True)
    with (folder / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        origin = source(role) / "model"
        dest = folder / "model"
        if not dest.exists():
            dest.symlink_to(os.path.relpath(origin, folder), target_is_directory=True)
        if dest.resolve() != origin.resolve():
            raise ValueError("Wrong training folder")
        file = dest / "model.safetensors"
        identity, fp = identities(file)
        if identity != ORIGINALS[role]:
            raise ValueError("Wrong text weights")
        info = {"parameters": identity[0], "bytes": file.stat().st_size, "digest": fp}
        data = {"settings": check_settings(), "model": fp, "backbone": identity[1]}
        for key, obj in [("export", info), ("matched", data)]:
            path = folder / (key + ".json")
            if path.exists() and read(path) != obj:
                raise ValueError("Conflicting source")
            write(path, obj)
        _, q4 = weights(name(role), FMT)
        if q4["source"] != fp:
            raise ValueError("Source changed")
        write(folder / "confirmed.json", {**data, "q4": q4["sha256"]})
        print("Verified", role, q4["bytes"], flush=True)


def run(role, mode):
    n = name(role)
    info = read(LAB / n / "confirmed.json")
    exported = pr.export_info(n, FMT)
    if info != {
        "settings": check_settings(),
        "model": exported["source"],
        "backbone": ORIGINALS[role][1],
        "q4": exported["sha256"],
    }:
        raise ValueError("Different export")
    pr.run(n, FMT, mode)


def jobs():
    from campaign import Work

    for role in WIDTHS:
        n = name(role)
        marker = LAB / n / "confirmed.json"
        yield Work(
            "matched-prepare-" + role,
            marker,
            ("python3", "-u", "matched_width.py", role, "prepare"),
        )
        for mode in pr.MODES:
            yield Work(
                "matched-" + role + "-" + mode,
                pr.destination(n, FMT, False) / (mode + "-complete.json"),
                (
                    "flock",
                    ".local/gpu.lock",
                    "python3",
                    "-u",
                    "memory_watch.py",
                    "matched_width.py",
                    role,
                    mode,
                ),
                (marker, pr.TOKENS),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=WIDTHS)
    p.add_argument("mode", choices=("prepare", *pr.MODES))
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.role)
    else:
        run(a.role, a.mode)
