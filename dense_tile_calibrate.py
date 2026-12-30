"""Measure alternate compact branches on 512 fixed unadapted Local inputs."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_tile_input as i
from binding_portable import checksum
from width_study import read

d, c, b = i.d, i.c, i.b
ORDER = (d.WIDE, *i.SMALL)
ROOT = i.ROOT / "calibration"
ROWS = 512


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown calibration model")
    return ROOT / (k + ".json")


def config(k):
    marker(k)
    return {
        "program": checksum(Path(__file__)),
        "native": i.built(),
        "setup": i.setup(),
        "file": d.config(k),
        "source": read(marker(b.BASE))["digest"] if k in b.m.ARMS else None,
    }


def checked(k, path=None):
    dest = marker(k)
    item = c.load(path or dest, config(k))
    raw = dest.with_suffix(".bin")
    if raw.stat().st_size != ROWS * i.STRIDE or checksum(raw) != item["raw"]:
        raise ValueError("Damaged calibration capture")
    return item


def reference(k, raw, ids, sha):
    c.d.capture_file(d.model(k), sha, ids, raw)
    with raw.open("r+b") as fp, d.marker(k).with_suffix(".bin").open("rb") as held:
        fp.seek(ROWS * i.STRIDE)
        for _ in range(256):
            if fp.read(i.STRIDE) != held.read(i.STRIDE):
                raise ValueError("Original capture changed")
        if fp.read(1):
            raise ValueError("Wrong calibration split")
        fp.truncate(ROWS * i.STRIDE)


def sample(k, raw, ids):
    checked(b.BASE)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with (
        marker(b.BASE).with_suffix(".bin").open("rb") as base,
        d.marker(k).with_suffix(".bin").open("rb") as own,
        raw.open("wb") as out,
        TemporaryDirectory(dir=ROOT) as temp,
    ):
        donor, output, log = (
            Path(temp) / s for s in ("source.bin", "output.bin", "launch.log")
        )
        for first in (0, 256):
            with donor.open("wb") as stream:
                for _ in range(256):
                    stream.write(base.read(i.STRIDE))
            rows = ids[first : first + 256]
            # The last four unpatched controls are only checked for identity.
            batch = rows + rows[::64] + ids[512::64]
            payload = (
                str(len(batch))
                + "\n"
                + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in batch)
            )
            with log.open("wb") as err:
                subprocess.run(
                    [i.EXE, d.model(k), donor, output, "4"],
                    input=payload,
                    text=True,
                    stderr=err,
                    env=env,
                    check=True,
                )
            if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
                raise ValueError("Offload missing")
            with donor.open("rb") as src, output.open("rb") as fp:
                for _ in range(256):
                    row = fp.read(i.STRIDE)
                    verify_input(row, src.read(i.STRIDE))
                    out.write(row)
                for h in range(4):
                    pos = 64 * h * i.STRIDE
                    fp.seek(pos)
                    expected = fp.read(i.STRIDE)
                    fp.seek((256 + h) * i.STRIDE)
                    if fp.read(i.STRIDE) != expected:
                        raise ValueError("Intervention changed on replay")
                    fp.seek((260 + h) * i.STRIDE)
                    own.seek(pos)
                    if fp.read(i.STRIDE) != own.read(i.STRIDE):
                        raise ValueError("Calibration rollback changed the model")
                if fp.read(1):
                    raise ValueError("Unexpected extra state")
        if base.read(1):
            raise ValueError("Wrong number of donor states")


def verify_input(row, src):
    if len(row) != i.STRIDE or len(src) != i.STRIDE:
        raise ValueError("Truncated calibration row")
    for off in range(0, 52 * i.VECTOR, 2 * i.VECTOR):
        if row[off : off + i.VECTOR] != src[off : off + i.VECTOR]:
            raise ValueError("Changed Local activation")


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    ROOT.mkdir(exist_ok=True, parents=True)
    d.checked(k)
    cfg = config(k)
    sha = cfg["file"]["model"]
    raw = dest.with_suffix(".partial")
    ids = c.d.inputs()
    if checksum(d.model(k)) != sha:
        raise ValueError("File changed")
    if k in b.m.ARMS:
        sample(k, raw, ids)
    else:
        reference(k, raw, ids, sha)
    if checksum(d.model(k)) != sha or cfg != config(k):
        raise ValueError("Deployment changed")
    item = {"raw": checksum(raw)}
    raw.replace(dest.with_suffix(".bin"))
    c.save(dest, cfg, item, lambda p: checked(k, p))
    print("Verified 512 calibration histories", k, flush=True)


def jobs():
    from campaign import Work

    for k in ORDER:
        req = [i.READY, d.marker(k)]
        if k in b.m.ARMS:
            req.append(marker(b.BASE))
        yield Work(
            "tiles-calibrate-" + k,
            marker(k),
            (*c.d.job().command[:-2], "dense_tile_calibrate.py", k),
            tuple(req),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
