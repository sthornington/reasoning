"""Collect all down-projection inputs with the uncorrected compact cuts active."""

import os
import subprocess
from pathlib import Path

import dense_position_capture as a
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n, c = a.n, a.c
v, p = n.v, n.p
ROOT = n.ROOT / "survivors"
SRC, EXE, SEAL = ROOT / "measure.cpp", ROOT / "measure", ROOT / "sealed.json"
LAYOUTS = (p.LOCAL, p.CONDITIONAL)
WIDTH = p.f.WIDTH
SIZE = 4 * (a.LAYERS * a.COUNT + 26) * WIDTH


def marker(k):
    if k not in LAYOUTS:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".json")


def source():
    text = a.code()
    if text.count(str(a.WIDTH)) < 10:
        raise ValueError("Recheck width references")
    return text.replace(str(a.WIDTH), str(WIDTH))


def cases():
    ids = c.d.inputs()
    samples = a.positions(list(map(len, ids)))
    return [[len(x), *x, *j] for x, j in zip(ids, samples, strict=True)]


def config():
    return {
        "program": checksum(Path(__file__)),
        "source": digest(source()),
        "cases": digest(cases()),
        "parent": read(a.SEEN)["digest"],
        "cuts": read(p.DONE)["digest"],
    }


def sealed(path=SEAL):
    data = c.load(path, config())
    if SRC.read_text() != source() or checksum(EXE) != data["exe"]:
        raise ValueError("Changed measurement")
    return data


def build():
    if SEAL.exists():
        return sealed()
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(SEAL, config(), {"exe": checksum(EXE)}, sealed)


def spec(k):
    return {
        "exe": sealed()["exe"],
        "layout": k,
        "reference": read(v.marker(k, v.TRACE))["digest"],
        "model": p.files()["files"][k],
    }


def checked(k, file=None):
    src = marker(k)
    data = c.load(file or src, spec(k))
    raw = src.with_suffix(".bin")
    if raw.stat().st_size != 768 * SIZE or checksum(raw) != data["sha256"]:
        raise ValueError("Changed compact inputs")
    return data


def split(src, out, ref):
    repeats = {}
    for j in range(780):
        x = src.read(SIZE)
        state = src.read(n.STRIDE)
        if len(x) != SIZE or len(state) != n.STRIDE:
            raise ValueError("Partial capture")
        if j < 768:
            out.write(x)
            if j % 64 == 0:
                repeats[j] = (x, state)
            if j >= 512 and state != ref.read(n.STRIDE):
                raise ValueError("Compact trace changed")
        elif repeats[(j - 768) * 64] != (x, state):
            raise ValueError("Inputs changed on replay")
    if src.read(1) or ref.read(1):
        raise ValueError("Unexpected trailing data")


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = spec(k)
    p.verify(k)
    v.traced(k)
    batch = cases()
    batch.extend(batch[::64])
    payload = (
        str(len(batch)) + "\n" + "".join(" ".join(map(str, z)) + "\n" for z in batch)
    )
    log = dest.with_suffix(".log")
    raw = dest.with_suffix(".raw")
    tmp = dest.with_suffix(".partial")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as fp:
        subprocess.run(
            [EXE, *p.paths(k), raw, "4"],
            input=payload,
            text=True,
            env=env,
            stderr=fp,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete offload")
    p.verify(k)
    with (
        raw.open("rb") as src,
        tmp.open("wb") as out,
        v.marker(k, v.TRACE).with_suffix(".bin").open("rb") as ref,
    ):
        split(src, out, ref)
    tmp.replace(dest.with_suffix(".bin"))
    c.save(
        dest,
        cfg,
        {"sha256": checksum(dest.with_suffix(".bin"))},
        lambda file: checked(k, file),
    )
    raw.unlink()
    print("Verified survivor inputs", k, flush=True)


def measurements(k):
    import numpy as np

    buf = np.memmap(
        marker(k).with_suffix(".bin"),
        dtype="<f4",
        mode="r",
        shape=(768, a.LAYERS * a.COUNT + 26, WIDTH),
    )
    return buf[:, -26:], buf[:, :-26].reshape(768, a.LAYERS, a.COUNT, WIDTH)


def jobs():
    from campaign import Work

    prefix = (*c.d.job().command[:-2], "dense_survivor_capture.py")
    yield Work("survivor-prepare", SEAL, (*prefix, "build"), (a.SEEN, p.DONE))
    prev = SEAL
    for k in LAYOUTS:
        yield Work(
            "survivor-measure-" + k,
            marker(k),
            (*prefix, k),
            (prev, v.marker(k, v.TRACE)),
        )
        prev = marker(k)


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
