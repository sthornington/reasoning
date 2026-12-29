"""Read private residuals and SwiGLU features at three possible ten-block cuts."""

import math
import os
import subprocess
import time
from pathlib import Path

import rule_covary as c
import rule_shield_inputs as inputs
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = c.r
ROOT = c.ROOT / "depth"
CPP = Path("rule_depth.cpp")
DONE = ROOT / "trace.json"
STATES = ROOT / "trace.bin"
STARTS = (5, 10, 14)
DROP = 10
WIDTH = 4864
HIDDEN = 3072
STRIDE = len(STARTS) * (WIDTH + 2 * HIDDEN)


def job():
    from campaign import Work

    return Work(
        "rule-depth-trace",
        DONE,
        (*r.job(r.TRAIN[0]).command[:-2], "rule_depth_trace.py"),
        (inputs.DONE, c.DONE),
    )


def sample(seq, n):
    # Spread 18 observations through the prefix. Keep all output boundaries.
    end = len(seq) - max(n, 4)
    if end < 18 or len(seq) > 512 or n <= 0:
        raise ValueError("Bad calibration sequence")
    return [i * end // 18 for i in range(18)] + list(range(end, len(seq)))


def calibration():
    # Hold each rule pair and each demonstration family together across formats.
    rows = []

    def add(kind, group, seq, n):
        split = ("fit", "fit", "select", "check")[group % 4]
        rows.append((kind, split, seq, sample(seq, n), n))

    demo = inputs.checked()
    for i in range(0, 64, 4):
        add("general", i // 8, *demo[i])
    for start in (64, 88, 112):
        for j in range(8):
            add("tools", j, *demo[start + 3 * j])
    train = r.b.a.teaching()
    if train != read(c.DONE)["config"]["train"] or set(train) != set(r.TRAIN):
        raise ValueError("Unexpected calibration data")
    for panel in r.TRAIN:
        seqs = r.b.g.panel_prompts(r.PANELS[panel])
        for group in range(12):
            i = next(i for i in train[panel] if i // 6 == group)
            for k in (2 * i, 2 * i + 1):
                seq = seqs[k][1]
                if seq[-4:] != [34, 35, 6566, 1058]:
                    raise ValueError("Wrong boundary")
                add("logic", group, seq, 1)
    if len(rows) != 88 or len({tuple(row[2]) for row in rows}) != len(rows):
        raise ValueError("Repeated calibration prompt")
    return rows


def config():
    rows = calibration()
    ref = read(r.marker(r.TRAIN[0]))["config"]
    libs = [
        checksum(r.test.t.BIN / x)
        for x in ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cuda.so")
    ]
    if ref["libs"] != libs:
        raise ValueError("Changed runtime")
    return {
        "version": 1,
        "model": ref["model"],
        "libs": libs,
        "source": digest(CPP.read_text()),
        "prompts": digest(rows),
        "positions": [[k, part, len(pos), n] for k, part, _, pos, n in rows],
        "starts": list(STARTS),
        "drop": DROP,
    }, rows


def size(cfg):
    return 4 * STRIDE * sum(n for _, _, n, _ in cfg["positions"])


def checked():
    doc = read(DONE)
    cfg, _ = config()
    data = doc["data"]
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < math.inf
        or STATES.stat().st_size != size(cfg)
        or checksum(STATES) != data["states"]
    ):
        raise ValueError("Changed trace")
    return data


def run():
    cfg, rows = config()
    path = r.model.path("project")
    if checksum(path) != cfg["model"]:
        raise ValueError("Changed source")
    exe = ROOT / "collect"
    r.test.t.build(CPP, exe)
    temp = STATES.with_suffix(".partial")
    payload = (
        str(len(rows))
        + "\n"
        + "".join(
            " ".join(map(str, (len(seq), *seq, len(pos), *pos))) + "\n"
            for _, _, seq, pos, _ in rows
        )
    )
    with DONE.with_suffix(".log").open("wb") as log:
        start = time.monotonic()
        proc = subprocess.run(
            [str(exe), str(path), str(temp)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            check=True,
            input=payload.encode(),
            stderr=log,
            stdout=subprocess.PIPE,
        )
        elapsed = time.monotonic() - start
    if (
        proc.stdout != f"verified {len(rows)}\n".encode()
        or temp.stat().st_size != size(cfg)
        or cfg != config()[0]
        or checksum(path) != cfg["model"]
    ):
        raise ValueError("Capture failed")
    temp.replace(STATES)
    data = {"seconds": elapsed, "states": checksum(STATES)}
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Verified", len(rows), size(cfg) // (4 * STRIDE), round(elapsed, 2))


if __name__ == "__main__":
    run()
