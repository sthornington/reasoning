"""Teacher-verified clue changes, native activations and an independent weight test."""

import math
import subprocess
import sys
from pathlib import Path

import dense_repack as d
import logic_teacher as teacher
import rule_card_trace as c
from binding_portable import checksum
from inquiry import write
from report_config import configuration
from skills_probe import digest
from width_study import read

g = teacher.g
ROOT = d.ROOT / "deduce"
EXE = ROOT / "tap"
TRACE = ROOT / "fit.bin"
FIT = ROOT / "edits.json"
TRAIN = "discovery"
BASE = "uniform"
LAST = "last"
ALL = "all"
SAVED = ("signed", "inverse", "permuted")
RESET = "reopen"
ORDER = (BASE, LAST, ALL, *SAVED, RESET)
HELD = ("test", "rep", "map")
N = 128
RATIO = 0.25
SEED = 371663
DIM = 3072
W = 8448


def marker(k):
    if k not in (TRAIN, *ORDER):
        raise ValueError("Invalid participant")
    return ROOT / (k + ".json")


def model(k):
    marker(k)
    return ROOT / (k + ".gguf") if k in SAVED else d.model(d.PACKED)


def source():
    return (*c.sources()[:2], Path("dense_deduction.cpp").read_text())


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, body in zip(
        ("network_head.h", "network_body.h", "tap.cpp"), source(), strict=True
    ):
        (ROOT / name).write_text(body)
    c.b.v.t.build(ROOT / "tap.cpp", EXE)


def rows(k):
    marker(k)
    return tuple(q for s in (("fit",) if k == TRAIN else HELD) for q in g.panel(s))


def verified(split):
    record = teacher.responses(split)
    if digest(record) != read(teacher.DONE)[split]:
        raise ValueError("Different teacher replies")
    answers = [r["answer"] for r in record]
    return teacher.metrics(g.panel(split), answers)["both"]


@configuration
def config(k):
    doc = None if k == TRAIN else read(FIT)
    ident = d.packed()["model"] if k not in SAVED else doc["data"]["files"][k]
    return {
        "version": 1,
        "file": k,
        "model": ident,
        "probe": digest(source()),
        "executable": checksum(EXE),
        "runtime": {
            lib: checksum(c.b.v.t.BIN / ("lib" + lib + ".so.1"))
            for lib in ("llama", "ggml", "ggml-base", "ggml-cpu", "ggml-cuda")
        },
        "cases": digest([(q.uid, c.b.v.render(g.DIRECT, q.prompt)) for q in rows(k)]),
        "fit": None if k == TRAIN else doc["digest"],
    }


def inputs(k):
    from dense_deduction_fit import records

    site, gains = -1, []
    keep = len(rows(k)) if k == TRAIN else 0
    if k != TRAIN:
        fit = records()
        if k in (LAST, ALL):
            site = fit["site"]
            gains = sorted(fit["gains"])
    lines = [
        f"{len(rows(k))} {keep} {site} {int(k == ALL)} {len(gains)}",
        *(f"{idx} {factor}" for idx, factor in gains),
    ]
    return ("\n".join(lines) + "\n").encode() + b"".join(
        c.b.v.request((g.DIRECT, q.prompt)) for q in rows(k)
    )


def decode(payload, count):
    first, *lines = payload.decode().splitlines()
    tokens = list(map(int, first.split()))
    if (
        len(tokens) != 26
        or len(set(tokens)) != 26
        or any(not 0 <= j < 131072 for j in tokens)
        or len(lines) != count
    ):
        raise ValueError("Missing letter scores")
    results = []
    for i, line in enumerate(lines):
        idx, n, top, second, *rest = line.split()
        scores = list(map(float, rest))
        if (
            int(idx) != i
            or len(scores) != 26
            or not all(map(math.isfinite, scores))
            or not 6 < int(n) <= 512
            or not 0 <= int(top) < 131072
            or not -1 <= int(second) < 131072
        ):
            raise ValueError("Invalid native output")
        if int(top) in tokens and scores[tokens.index(int(top))] != max(scores):
            raise ValueError("Top token disagreement")
        results.append([int(n), int(top), scores, int(second)])
    return {"letters": tokens, "results": results}


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or doc["digest"] != digest(data)
        or len(data["results"]) != len(rows(k))
        or any(
            (end >= 0) != (k != TRAIN and first in data["letters"])
            for _, first, _, end in data["results"]
        )
    ):
        raise ValueError("Invalid measurement")
    if k == TRAIN:
        if (
            TRACE.stat().st_size != len(rows(k)) * 26 * (W + DIM) * 4
            or checksum(TRACE) != data["features"]
        ):
            raise ValueError("Wrong features")
    elif k != BASE:
        ref = read(marker(BASE))["data"]
        if (
            data["letters"] != ref["letters"]
            or [v[0] for v in data["results"]] != [v[0] for v in ref["results"]]
            or (k == RESET and data != ref)
        ):
            raise ValueError("Changed observations or failed rollback")
    return data


def run(k):
    if marker(k).exists():
        checked(k)
        return
    if k == TRAIN:
        build()
    else:
        checked(TRAIN)
    cfg = config(k)
    if checksum(model(k)) != cfg["model"]:
        raise ValueError("Unexpected deployment")
    tmp = ROOT / (k + ".partial")
    with (ROOT / (k + ".log")).open("wb") as log:
        output = subprocess.check_output(
            [EXE, model(k), tmp, "gpu"], input=inputs(k), stderr=log
        )
    data = decode(output, len(rows(k)))
    if b"offloaded 27/27 layers to GPU" not in (ROOT / (k + ".log")).read_bytes():
        raise ValueError("Offload failed")
    if cfg != config(k) or checksum(model(k)) != cfg["model"]:
        raise ValueError("Changed deployment")
    if k == TRAIN:
        tmp.replace(TRACE)
        data["features"] = checksum(TRACE)
    elif tmp.stat().st_size:
        raise ValueError("Held states retained")
    else:
        tmp.unlink()
    p = marker(k).with_suffix(".pending")
    write(p, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, p)
    p.replace(marker(k))
    print("Verified", k, len(rows(k)), "prompts", flush=True)


def jobs():
    from campaign import Work

    native = d.job().command[:-2]
    yield Work(
        "deduction-observe",
        marker(TRAIN),
        (*native, "dense_deduction.py", TRAIN),
        (teacher.DONE, d.DONE),
    )
    yield Work(
        "deduction-distill",
        FIT,
        ("./torch-run", "dense_deduction_fit.py"),
        (marker(TRAIN),),
    )
    for i, k in enumerate(ORDER):
        deps = (FIT, marker(ORDER[i - 1])) if i else (FIT,)
        yield Work(
            "deduction-" + k, marker(k), (*native, "dense_deduction.py", k), deps
        )


if __name__ == "__main__":
    run(sys.argv[1])
