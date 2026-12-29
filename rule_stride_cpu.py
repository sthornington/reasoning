"""Replay actual GGUF files on a CPU-only sample while the GB10 scores full tasks."""

import fcntl
import math
import os
import subprocess
import sys
from pathlib import Path

import rule_prefix_edit as p
import rule_sequence as seq
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

ex = p.ex
ROOT = p.ROOT / "shrink"
REF = ROOT / "during.bin"
BIN = ROOT / "runner"
SOURCE = Path("rule_stride.cpp")
BUILD = seq.j.g.t.r.test.t
THREADS = 6
TOTAL = 16
INITIAL = ("during", "shield", "prefix-own")


def selection():
    data = ex.checked("shield", "draft")
    prompts = ex.ordered(read(ex.INPUTS))
    rows = []
    for j in range(TOTAL):
        i = 4 * (p.FITTER + j) + j % 4
        prompt = prompts[i]
        work = data["work"][i]
        if len(work) < p.CAP or prompt[-1] != 34:
            raise ValueError("Short trajectory")
        ids = prompt + work[: p.CAP - 1]
        positions = [
            len(prompt) - 1 + i * (p.CAP - 1) // (p.SAMPLES - 1)
            for i in range(p.SAMPLES)
        ]
        if positions[-1] != len(ids) - 1 or len(ids) > 512 or len(set(positions)) != 24:
            raise ValueError("Wrong positions")
        rows.append([len(ids), *ids, *positions])
    return (
        str(len(rows)) + "\n" + "".join(" ".join(map(str, row)) + "\n" for row in rows)
    )


def marker(name):
    return ROOT / ("cpu-" + name + ".json")


def files(name):
    if name in ex.ROLES:
        return ex.files(name)
    if name == "prefix-own":
        return p.narrow.MODEL, p.path(name)
    import rule_stride

    return p.narrow.MODEL, rule_stride.path(name)


def config(name, payload):
    if name in ex.ROLES:
        spec = ex.config(name, "draft")
        base, adapter = spec["model"], spec["adapter"]
    else:
        base = read(p.DONE)["config"]["base"]["base"]
        if name == "prefix-own":
            adapter = p.checked()["files"][name]["sha256"]
        else:
            import rule_stride

            adapter = rule_stride.checked()["files"][name]["sha256"]
    return {
        "version": 1,
        "role": name,
        "base": base,
        "adapter": adapter,
        "inputs": digest(payload),
        "threads": THREADS,
        "code": checksum(SOURCE),
        "runner": checksum(BIN),
        "libs": [
            checksum(BUILD.BIN / ("lib" + lib + ".so"))
            for lib in ("llama", "ggml", "ggml-base", "ggml-cpu")
        ],
        "reference": None if name == "during" else read(marker("during"))["cache"],
    }


def validate(name, values):
    if len(values) != TOTAL:
        raise ValueError("Incomplete CPU audit")
    for i, row in enumerate(values):
        if (
            len(row) != (2 if name == "during" else 4)
            or row[0] != i
            or not 0 < row[1] < math.inf
        ):
            raise ValueError("Wrong positions or no elapsed time")
        if name != "during" and not (
            row[2].is_integer() and 0 <= row[2] <= p.SAMPLES and 0 <= row[3] < math.inf
        ):
            raise ValueError("Invalid token statistics")


def checked(name, file=None, payload=None):
    doc = read(file or marker(name))
    values = doc["rows"]
    if (
        doc["config"] != config(name, payload or selection())
        or digest((values, doc["cache"])) != doc["digest"]
    ):
        raise ValueError("Different CPU inputs")
    validate(name, values)
    if name != "during" and doc["cache"] != doc["config"]["reference"]:
        raise ValueError("Reference changed")
    return values


def run(name, payload):
    model, adapter = files(name)
    cfg = config(name, payload)

    def verify():
        if checksum(model) != cfg["base"] or checksum(adapter) != cfg["adapter"]:
            raise ValueError("Unverified weights")
        if name != "during" and checksum(REF) != cfg["reference"]:
            raise ValueError("Wrong donor cache")

    verify()
    print("Measuring", name, flush=True)
    file = marker(name)
    with (
        file.with_suffix(".log").open("w") as log,
        file.with_suffix(".progress").open("w") as progress,
    ):
        subprocess.run(
            [
                BIN,
                "write" if name == "during" else "read",
                model,
                adapter,
                REF,
                str(THREADS),
            ],
            input=payload,
            text=True,
            stdout=progress,
            stderr=log,
            check=True,
        )
    lines = file.with_suffix(".progress").read_text().splitlines()
    if (
        not lines
        or lines[-1] != "RESTORED"
        or REF.stat().st_size != TOTAL * p.SAMPLES * 131072 * 4
    ):
        raise ValueError("Missing rollback or short cache")
    values = [list(map(float, x.split())) for x in lines[:-1]]
    validate(name, values)
    verify()
    cache = checksum(REF)
    tmp = file.with_suffix(".pending.json")
    write(
        tmp,
        {
            "config": cfg,
            "cache": cache,
            "rows": values,
            "digest": digest((values, cache)),
        },
    )
    checked(name, tmp, payload)
    tmp.replace(file)
    print("Verified", name, round(sum(r[1] for r in values), 1), "seconds", flush=True)


def main(baselines):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Requires CPU inference")
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker("during").exists():
            BUILD.build(SOURCE, BIN)
        names = list(INITIAL)
        if not baselines:
            import rule_stride

            names.extend(rule_stride.SCALES)
        payload = selection()
        for name in names:
            if marker(name).exists():
                checked(name, payload=payload)
            else:
                run(name, payload)


if __name__ == "__main__":
    main(sys.argv[1:] == ["initial"])
