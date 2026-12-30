"""Exchange a readable comparison component while retaining the original output path."""

import math
import os
import random
import subprocess

import rule_vote_head as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d = h.d
v, pos, f = d.v, d.pos, d.f
ROOT = h.ROOT / "exchange"
DONE = ROOT / "results.json"
SRC = ROOT / "normal.cpp"
EXE = ROOT / "normal"
STAGES = ("full", "normal", "complement", "random")


def donor(i):
    return i + (8, 4, -8)[i % 12 // 4]


def unit(xs):
    norm = math.sqrt(sum(a * a for a in xs))
    if not norm > 0:
        raise ValueError("Empty direction")
    return [x / norm for x in xs]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def axes(weights):
    rng = random.Random(317009)
    w = unit(weights)
    r = [rng.gauss(0, 1) for _ in w]
    p = dot(w, r)
    return w, unit([x - p * y for x, y in zip(r, w, strict=True)])


def split(a, b, axis, noise):
    p = dot(b, axis) - dot(a, axis)
    return (
        b,
        [x + p * y for x, y in zip(a, axis, strict=True)],
        [x - p * y for x, y in zip(b, axis, strict=True)],
        [x + p * y for x, y in zip(a, noise, strict=True)],
    )


def source():
    s = pos.source()
    if s.count("l_out-23") != 1:
        raise ValueError("Unexpected runtime")
    return s.replace("l_out-23", "l_out-14")


def cfg():
    if source() != SRC.read_text():
        raise ValueError("Different exchange runtime")
    return {
        "training": h.setup(),
        "src": checksum(SRC),
        "exe": checksum(EXE),
        "inputs": digest(d.pos.inputs()),
        "captures": read(d.marker("low"))["hashes"],
        "model": d.setup("low")["model"],
        "adapter": d.setup("low")["adapter"],
        "seed": 317009,
        "donors": [donor(i) for i in range(pos.N)],
    }


def reference(stream, i):
    stream.seek(i * d.tr.STRIDE + 29 * f.VECTOR.size)
    x = stream.read(f.VECTOR.size)
    stream.seek((i + 1) * d.tr.STRIDE - f.CAPTURE.size)
    return x + stream.read(f.CAPTURE.size)


def intervention():
    from contextlib import ExitStack

    weights = f.VECTOR.unpack((h.ROOT / "middle.bin").read_bytes()[:-4])
    axis, noise = axes(weights)
    with ExitStack() as stack:
        files = [stack.enter_context((ROOT / (s + ".set")).open("wb")) for s in STAGES]
        with d.trace("low").open("rb") as stream:
            for i in range(pos.N):
                a, b = [
                    f.VECTOR.unpack(reference(stream, k)[: f.VECTOR.size])
                    for k in (i, donor(i))
                ]
                for path, x in zip(files, split(a, b, axis, noise), strict=True):
                    path.write(f.VECTOR.pack(*x))
                    path.write(bytes(f.CAPTURE.size))


def replay():
    with d.trace("low").open("rb") as stream:
        original = [reference(stream, i) for i in range(pos.N)]
    results = {}
    for stage in STAGES:
        changes = []
        with (ROOT / (stage + ".bin")).open("rb") as raw:
            for i, j in pos.order("last"):
                record = raw.read(pos.STRIDE)
                if record[: f.VECTOR.size] != original[i][: f.VECTOR.size]:
                    raise ValueError("Different recipient")
                if j < 0:
                    if record != original[i]:
                        raise ValueError("Failed identity or restoration")
                    continue
                if j != i or i != len(changes):
                    raise ValueError("Unexpected donor index")
                logits = f.CAPTURE.unpack(record[f.VECTOR.size :])[-4:]
                changes.append([f.winner(logits), f.margin(logits)])
            if raw.read(1) or len(changes) != pos.N:
                raise ValueError("Wrong response count")
        results[stage] = changes
    return results


def checked(file=None):
    doc = read(file or DONE)
    if (
        doc["config"] != cfg()
        or doc["digest"] != digest(doc["data"])
        or doc["data"] != replay()
    ):
        raise ValueError("Exchange mismatch")
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "vote-normal-exchange",
        DONE,
        (*pos.job().command[:-1], "rule_vote_normal.py"),
        (h.marker("third"), d.DONE),
    )


def run():
    h.checked("third")
    d.checked_capture("low")
    ROOT.mkdir(exist_ok=True, parents=True)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)
    config = cfg()

    def verify():
        if (
            checksum(v.BASE) != config["model"]
            or checksum(v.ADAPTER) != config["adapter"]
        ):
            raise ValueError("Model drift")

    verify()
    intervention()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    plan = pos.order("last")
    pairs = pos.inputs()
    lines = [str(len(plan))]
    for i, j in plan:
        x = pairs[i][0]
        lines.append(" ".join(map(str, [len(x), *x, j])))
    for stage in STAGES:
        logfile = ROOT / (stage + ".log")
        with logfile.open("wb") as log:
            subprocess.run(
                [
                    EXE,
                    v.BASE,
                    v.ADAPTER,
                    ROOT / (stage + ".bin"),
                    str(v.THREADS),
                    ROOT / (stage + ".set"),
                ],
                text=True,
                input="\n".join(lines) + "\n",
                env=env,
                stderr=log,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in logfile.read_bytes():
            raise ValueError("Incomplete GPU load")
    verify()
    results = replay()
    tmp = DONE.with_suffix(".pending")
    write(tmp, {"config": config, "data": results, "digest": digest(results)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified interventions", len(results) * pos.N, flush=True)


if __name__ == "__main__":
    run()
