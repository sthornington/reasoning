"""Observe token-level attention inputs in the frozen student. No generated work."""

import math
import subprocess
import sys
import time
from pathlib import Path

import rule_boundary as r
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

PANELS = (*r.TRAIN, "Fifth")
LAYERS = (5, 13, 25)
ROOT = r.ROOT / "keys"
CPP = Path("rule_keys.cpp")
EXE = ROOT / "capture"


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown prompt panel")
    return ROOT / (panel + ".json")


def states(panel):
    return marker(panel).with_suffix(".bin")


def job(panel):
    from campaign import Work

    prev = r.job(panel)
    return Work(
        "rule-keys-" + panel.lower(),
        marker(panel),
        (*prev.command[:-2], "rule_keys.py", panel),
        (prev.marker,),
    )


def config(panel):
    marker(panel)
    src, items = r.config(panel)
    if src != read(r.marker(panel))["config"]:
        raise ValueError("Different prompt panel")
    seqs = [v for v, _, _ in items]
    if len(seqs) != 144 or any(not 0 < len(v) <= 256 or v[-1] != 34 for v in seqs):
        raise ValueError("Unexpected input boundary")
    return {
        "model": src["model"],
        "libs": src["libs"],
        "runner": digest(CPP.read_text()),
        "panel": panel,
        "tokens": digest(seqs),
        "lengths": list(map(len, seqs)),
        "layers": list(LAYERS),
    }, seqs


def checked(panel):
    cfg, _ = config(panel)
    doc = read(marker(panel))
    data = doc["data"]
    if (
        cfg != doc["config"]
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < math.inf
        or states(panel).stat().st_size != 4 * 3072 * len(LAYERS) * sum(cfg["lengths"])
        or checksum(states(panel)) != data["states"]
    ):
        raise ValueError("Changed attention inputs")
    return data


def run(panel):
    with r.trial.mix.source_snapshot():
        cfg, seqs = config(panel)
        path = r.model.path("project")
        if checksum(path) != cfg["model"]:
            raise ValueError("Wrong checkpoint")
        ROOT.mkdir(parents=True, exist_ok=True)
        r.test.t.build(CPP, EXE)
        temp = states(panel).with_suffix(".partial")
        log = marker(panel).with_suffix(".log")
        payload = (
            str(len(seqs))
            + "\n"
            + "".join(" ".join(map(str, (len(v), *v))) + "\n" for v in seqs)
        )
        with log.open("wb") as out:
            start = time.monotonic()
            proc = subprocess.run(
                [str(EXE), str(path), str(temp)],
                check=False,
                input=payload.encode(),
                stdout=subprocess.PIPE,
                stderr=out,
            )
            elapsed = time.monotonic() - start
        if proc.returncode or proc.stdout != b"verified 144\n":
            print(log.read_text(errors="replace")[-480:])
            raise RuntimeError("Attention capture failed")
        if (
            checksum(path) != cfg["model"]
            or cfg != config(panel)[0]
            or temp.stat().st_size != 4 * 3072 * len(LAYERS) * sum(cfg["lengths"])
        ):
            raise ValueError("Inputs changed")
        data = {"states": checksum(temp), "seconds": elapsed}
        temp.replace(states(panel))
        write(marker(panel), {"config": cfg, "data": data, "digest": digest(data)})
        checked(panel)
        print("Verified", panel, len(seqs), sum(cfg["lengths"]), round(elapsed, 2))


if __name__ == "__main__":
    run(sys.argv[1])
