"""Transplant the fitted attention signal into one decision and test full replies."""

import ast
import math
import struct
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile

import rule_covary as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = fit.r
ROOT = fit.ROOT / "exchange"
DONE = ROOT / "answers.json"
CPP = Path("rule_covary.cpp")
EXE = ROOT / "exchange"
ARMS = (
    "empty",
    "after",
    "five",
    "middle",
    "late",
    "mean",
    "last",
    "rule",
    "clues",
    "reverse",
    "double",
    "early",
    "early-double",
)
INPUTS = ((5, "heads"), (13, "heads"), (25, "heads"), (5, "mean"), (5, "last"))


def job():
    from campaign import Work

    return Work(
        "rule-covary-exchange",
        DONE,
        (*r.job(fit.TEST).command[:-2], "rule_covary_trial.py"),
        (fit.DONE, r.marker(fit.TEST)),
    )


def sources():
    short, long, driver = r.sources()
    i = driver.index('        sample("gate",')
    j = driver.index("        require(normal==answer(", i)
    return short, long, driver[:i] + CPP.read_text() + driver[j:]


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, text in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", CPP.name), sources(), strict=True
    ):
        (ROOT / name).write_text(text)
    r.test.t.build(ROOT / CPP.name, EXE)


def matrix(raw):
    """Read a fixed-shape, C-order, little-endian NumPy array on the native host."""
    if raw[:8] != b"\x93NUMPY\x01\x00" or len(raw) < 10:
        raise ValueError("Unknown matrix encoding")
    end = 10 + int.from_bytes(raw[8:10], "little")
    if len(raw) != end + 144 * 12 * 8 or ast.literal_eval(
        raw[10:end].decode("ascii")
    ) != {"descr": "<f8", "fortran_order": False, "shape": (144, 12)}:
        raise ValueError("Changed score layout")
    rows = list(struct.iter_unpack("<12d", raw[end:]))
    if any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError("Nonfinite signal")
    return rows


def config():
    panel = fit.TEST
    study = fit.checked()
    cfg, items = r.config(panel)
    native = read(r.marker(panel))
    if (
        cfg != native["config"]
        or digest(native["data"]) != native["digest"]
        or checksum(r.states(panel)) != native["data"]["states"]
    ):
        raise ValueError("Changed reference")
    mats = []
    for layer, key in INPUTS:
        with ZipFile(fit.path(layer)) as f:
            mats.append(matrix(f.read(key + ".npy")))
    payload = [*cfg["rows"], *cfg["near"], len(items)]
    for i in range(0, len(items), r.BATCH):
        for seq, _, _ in items[i : i + r.BATCH]:
            payload.extend([len(seq), *seq])
        for m in mats:
            for row in m[i : i + r.BATCH]:
                payload.extend(row)
    return (
        {
            "model": cfg["model"],
            "version": 1,
            "probe": digest(study),
            "reference": digest(native),
            "runner": digest(sources()),
            "payload": digest(payload),
            "arms": list(ARMS),
        },
        items,
        payload,
    )


def validate(data):
    r.validate(data, arms=ARMS)
    ref = read(r.marker(fit.TEST))["data"]
    if any(data[k] != ref[k] for k in ("states", "work")) or any(
        data["results"][k] != ref["results"][k] for k in ("empty", "after")
    ):
        raise ValueError("Changed original prompt or work")


def checked():
    doc = read(DONE)
    if doc["config"] != config()[0] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed swaps")
    validate(doc["data"])
    return doc["data"]


def run():
    with r.trial.mix.source_snapshot():
        cfg, items, request = config()
        path = r.model.path("project")
        if checksum(path) != cfg["model"]:
            raise ValueError("Changed deployment")
        build()
        tmp = DONE.with_suffix(".partial")
        log = DONE.with_suffix(".log")
        with log.open("wb") as fp:
            start = time.monotonic()
            p = subprocess.run(
                [str(EXE), str(path), str(tmp)],
                input=(" ".join(map(str, request)) + "\n").encode(),
                stdout=subprocess.PIPE,
                stderr=fp,
                check=True,
            )
            elapsed = time.monotonic() - start
        data = r.parse(p.stdout.decode("ascii"), items, ARMS)
        data.update(
            seconds=elapsed,
            states=checksum(tmp),
            buffers=r.test.d.budgets(
                log.read_text(errors="replace"), r.test.d.t.m.BASE, adapter=False
            ),
        )
        validate(data)
        if checksum(path) != cfg["model"] or cfg != config()[0]:
            raise ValueError("Changed source")
        tmp.unlink()
        write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    print(
        "Verified",
        {
            k: len(fit.probe.trace.PAIRS(v["scores"]))
            for k, v in data["results"].items()
        },
    )


if __name__ == "__main__":
    run()
