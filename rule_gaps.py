"""Causal next-token effects of skipping one or two blocks of the original student."""

import math
import subprocess
import time
from pathlib import Path

import rule_depth_trace as t
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ROOT = t.ROOT / "gaps"
DONE = ROOT / "bypass.json"
STATES = ROOT / "states.bin"
EXE = ROOT / "scan"
WINDOWS = tuple(
    (end - n + 1, end) for end in range(6, 25) for n in (1, 2) if end - n >= 5
)
STRIDE = 20 * (t.WIDTH + t.HIDDEN)
ARMS = ("least", "leastfit", "most", "mostfit")


def job():
    from campaign import Work

    return Work("rule-gaps", DONE, (*t.job().command[:-1], "rule_gaps.py"), (t.DONE,))


def sources():
    src = Path("rule_depth_patch.cpp").read_text()
    return [
        src[: src.index("struct Tap")],
        src[src.index("struct Network") : src.index("struct Example")],
        Path("rule_gaps.cpp").read_text(),
    ]


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for p, s in zip(
        ("network_head.h", "network_body.h", "scan.cpp"), sources(), strict=True
    ):
        (ROOT / p).write_text(s)
    t.r.test.t.build(ROOT / "scan.cpp", EXE)


def config():
    old, rows = t.config()
    if old != read(t.DONE)["config"]:
        raise ValueError("Unexpected calibration")
    return {
        "version": 1,
        "model": old["model"],
        "decoder": digest(sources()),
        "control": digest(old),
        "windows": [list(x) for x in WINDOWS],
    }, rows


def size(rows):
    return 4 * STRIDE * sum(len(p) for _, split, _, p, _ in rows if split == "fit")


def payload(rows):
    lines = [str(len(rows))]
    for _, part, seq, pos, n in rows:
        if part != "fit":
            seq = seq[: len(seq) - n + 1]
            pos = []
        lines.append(" ".join(map(str, (len(seq), *seq, len(pos), *pos))))
    return ("\n".join(lines) + "\n").encode()


def parse(raw, rows):
    lines = iter(raw.decode("ascii").splitlines())

    def measurement(label):
        tag, a, d = next(lines, "").split()
        token = int(a)
        kl = float(d)
        if label != tag or not 0 <= token < 131072 or not 0 <= kl < math.inf:
            raise ValueError("Bad intervention")
        return token, kl

    results = []
    for _, part, _, p, _ in rows:
        if part == "fit":
            if not p or next(lines, None) != f"FIT {len(p)}":
                raise ValueError("Missing features")
            continue
        original, err = measurement("original")
        if err:
            raise ValueError("Inconsistent baseline")
        one = []
        for a, b in WINDOWS:
            token, kl = measurement(f"{a}-{b}")
            one.append([token != original, kl])
        if next(lines, None) != "RESTORED":
            raise ValueError("Rollback not confirmed")
        results.append(one)
    if next(lines, None) is not None:
        raise ValueError("Extra readings")
    return results


def validate(data, rows):
    vals = data["effects"]
    if (
        len(vals) != sum(part != "fit" for _, part, *_ in rows)
        or not 0 < data["seconds"] < math.inf
        or any(
            len(e) != len(WINDOWS)
            or any(type(flip) is not bool or not 0 <= kl < math.inf for flip, kl in e)
            for e in vals
        )
    ):
        raise ValueError("Invalid bypass result")


def checked():
    doc = read(DONE)
    cfg, rows = config()
    data = doc["data"]
    validate(data, rows)
    if (
        doc["config"] != cfg
        or digest(data) != doc["digest"]
        or STATES.stat().st_size != size(rows)
        or checksum(STATES) != data["states"]
    ):
        raise ValueError("Changed bypass experiment")
    return data


def run():
    cfg, rows = config()
    path = t.r.model.path("project")
    if checksum(path) != cfg["model"]:
        raise ValueError("Changed parent")
    build()
    temp = STATES.with_suffix(".partial")
    with DONE.with_suffix(".log").open("wb") as log:
        start = time.monotonic()
        proc = subprocess.run(
            [str(EXE), str(path), str(temp), "gpu"],
            input=payload(rows),
            stderr=log,
            stdout=subprocess.PIPE,
            check=True,
        )
        elapsed = time.monotonic() - start
    results = parse(proc.stdout, rows)
    if (
        temp.stat().st_size != size(rows)
        or cfg != config()[0]
        or checksum(path) != cfg["model"]
    ):
        raise ValueError("Incomplete run")
    data = {"seconds": elapsed, "effects": results, "states": checksum(temp)}
    validate(data, rows)
    temp.replace(STATES)
    write(DONE, {"data": data, "config": cfg, "digest": digest(data)})
    checked()
    print("Verified", len(results), len(WINDOWS), round(elapsed, 2))


if __name__ == "__main__":
    run()
