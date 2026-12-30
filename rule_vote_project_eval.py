"""Reload and score actual GGUF projection edits without a custom readout."""

import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from time import monotonic

import rule_vote_head as h
import rule_vote_project as p
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

SRC = Path("rule_vote_project_native.cpp")
CPU_PAIRS = (1, 6, 13, 18)
v = h.v
WIDTHS = {s.width: s for s in p.STUDIES}


def ids(device):
    if device == "gpu":
        return list(range(864))
    if device == "cpu":
        return [i for i in range(864) if i // 36 in CPU_PAIRS]
    raise ValueError("Unregistered evaluation")


def binary(device):
    ids(device)
    return p.ROOT / device / "native"


def build(device):
    dst = binary(device)
    if not dst.exists():
        v.runner.BUILD.build(SRC, dst)
        write(
            dst.with_suffix(".build"),
            {"source": checksum(SRC), "compiled": checksum(dst)},
        )
    build_info = read(dst.with_suffix(".build"))
    if build_info != {"source": checksum(SRC), "compiled": checksum(dst)}:
        raise ValueError("Changed native executable")
    return build_info


def order(s, device):
    return (s.PARENT, *(s.ARMS[:3] if device == "cpu" else s.ARMS), s.reset)


def marker(s, k, device):
    if k not in order(s, device):
        raise ValueError("Unknown file")
    return p.ROOT / device / (k + ".json")


def paths(s, k):
    model, adapter = p.files(s.width)
    return model, adapter if k in (s.PARENT, s.reset) else s.path(k)


def config(s, k, device):
    marker(s, k, device)
    record = p.parent(s) if k in (s.reset, s.PARENT) else p.records()["files"][k]
    return {
        "forecast": read(p.FORECAST)["digest"],
        "questions": h.u.PIN,
        "input": h.d.pos.PIN,
        "file": k,
        "device": device,
        "model": record["model"],
        "adapter": record["sha256"],
        "threads": 4 if device == "cpu" else v.THREADS,
        "ids": digest(ids(device)),
        "runtime": checksum(v.layer_runtime.LIB),
        "native": build(device),
    }


def decode(raw, n):
    rows = []
    for _ in range(n):
        scores = list(struct.unpack("<4f", raw.read(16)))
        tokens, text = h.read_reply(raw)
        if h.d.f.winner(scores) != tokens[0]:
            raise ValueError("Inconsistent first choice")
        rows.append([tokens, text, scores])
    if raw.read(1):
        raise ValueError("Unexpected extra response")
    return rows


def buffers(log, device):
    if device == "gpu":
        return h.buffers(log)
    if "offloaded 27/27 layers to GPU" in log or "CUDA0 model buffer" in log:
        raise ValueError("Unexpected offload")
    out = {
        a + " " + b: float(n)
        for a, b, n in re.findall(r"(\S+)\s+(\w+) buffer size\s*=\s*([0-9.]+) MiB", log)
    }
    if not out or not any(key.endswith("model") for key in out):
        raise ValueError("No CPU model")
    return out


def checked(s, k, device, file=None):
    dest = marker(s, k, device)
    doc = read(file or dest)
    data = doc["data"]
    if (
        doc["config"] != config(s, k, device)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < math.inf
    ):
        raise ValueError("Different generation")
    with dest.with_suffix(".raw").open("rb") as stream:
        rows = decode(stream, len(ids(device)))
    if (
        digest(rows) != data["responses"]
        or buffers(dest.with_suffix(".log").read_text(errors="replace"), device)
        != data["buffers"]
    ):
        raise ValueError("Changed generation")
    if k == s.reset and rows != checked(s, s.PARENT, device):
        raise ValueError("Rollback changed replies")
    return rows


def run(s, k, device):
    if device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Hide GPUs for CPU work")
    dest = marker(s, k, device)
    if dest.is_file():
        checked(s, k, device)
        return
    p.forecasts()
    cfg = config(s, k, device)
    model, adapter = paths(s, k)

    def verify():
        if cfg["model"] != checksum(model) or cfg["adapter"] != checksum(adapter):
            raise ValueError("Changed deployment")

    verify()
    batch = [x for x, _ in h.d.pos.inputs()]
    samples = [batch[i] for i in ids(device)]
    lines = [" ".join(map(str, [len(x), *x])) for x in samples]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    path = dest.with_suffix(".raw")
    log = dest.with_suffix(".log")
    print("Starting", device, k, len(samples), flush=True)
    start = monotonic()
    with log.open("wb") as out:
        subprocess.run(
            [
                binary(device),
                model,
                adapter,
                path,
                str(cfg["threads"]),
                device,
                str(len(samples)),
            ],
            input="\n".join(lines) + "\n",
            text=True,
            env=env,
            stderr=out,
            check=True,
        )
    elapsed = monotonic() - start
    verify()
    with path.open("rb") as stream:
        batch = decode(stream, len(samples))
    data = {
        "seconds": elapsed,
        "buffers": buffers(log.read_text(errors="replace"), device),
        "responses": digest(batch),
    }
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(s, k, device, tmp)
    tmp.replace(dest)
    print("Verified", device, k, elapsed, flush=True)


def native_job(s, k):
    from campaign import Work

    dependencies = [p.FORECAST]
    if k != s.PARENT:
        dependencies.append(marker(s, s.PARENT, "gpu"))
    if k == s.reset:
        dependencies.extend(marker(s, a, "gpu") for a in s.ARMS)
    return Work(
        "vote-native-" + k,
        marker(s, k, "gpu"),
        (*h.d.pos.job().command[:-1], "rule_vote_project_eval.py", "gpu", s.width, k),
        tuple(dependencies),
    )


def third_file(s, k):
    marker(s, k, "gpu")
    return p.ROOT / "third" / (k + ".json")


def third_job(s, k):
    from campaign import Work

    dependencies = [marker(s, k, "gpu"), h.marker("third")]
    if k != s.PARENT:
        dependencies.append(third_file(s, s.PARENT))
    if k == s.reset:
        dependencies.extend(third_file(s, a) for a in s.ARMS)
    return Work(
        "vote-project-third-" + k,
        third_file(s, k),
        (*h.d.pos.job().command[:-1], "rule_vote_project_eval.py", "third", s.width, k),
        tuple(dependencies),
    )


def third_config(s, k):
    original = h.fin.config("parent", "direct")
    original.pop("tokens")
    ref = p.parent(s) if k in (s.PARENT, s.reset) else p.records()["files"][k]
    return {
        **original,
        "arm": k,
        "model": ref["model"],
        "adapter": ref["sha256"],
        "cases": h.PIN,
        "study": "projection-third",
    }


def third_checked(s, k, file=None):
    doc = read(file or third_file(s, k))
    data = doc["data"]
    if (
        doc["config"] != third_config(s, k)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < math.inf
    ):
        raise ValueError("Wrong third panel")
    h.fin.station.validate_buffers(data["buffers"])
    if k == s.reset:
        third_checked(s, s.PARENT)
        if data["replies"] != read(third_file(s, s.PARENT))["data"]["replies"]:
            raise ValueError("Third panel did not repeat")
    return h.metrics("third", data["replies"])


def third_run(s, k):
    dst = third_file(s, k)
    dst.parent.mkdir(exist_ok=True, parents=True)
    cfg = third_config(s, k)
    data = h.fin.student(cfg, dst, h.third(), paths(s, k))
    tmp = dst.with_suffix(".pending")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    correct, group = third_checked(s, k, tmp)
    tmp.replace(dst)
    print("Third", k, len(correct), len(group), flush=True)


def rapid_jobs():
    import rule_anchor_trial as trial

    yield from p.jobs()
    for s in p.STUDIES:
        yield native_job(s, s.PARENT)
        yield native_job(s, s.ARMS[0])
        yield trial.job(s.ARMS[0], "direct")
    for s in p.STUDIES:
        yield third_job(s, s.PARENT)
        yield third_job(s, s.ARMS[0])


def further_jobs():
    import rule_anchor_trial as trial

    for index in (2, 1, 4, 3, 5):
        for s in p.STUDIES:
            yield native_job(s, s.ARMS[index])
            yield trial.job(s.ARMS[index], "direct")
    for s in p.STUDIES:
        yield native_job(s, s.reset)
        yield trial.job(s.reset, "direct")
    for s in p.STUDIES:
        for k in (*s.ARMS[1:], s.reset):
            yield third_job(s, k)
        for k in (*s.ARMS, s.reset):
            yield trial.job(k, "year")
        for panel in ("fresh", "locked"):
            for k in s.ARMS:
                yield trial.job(k, panel)


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        for s in p.STUDIES:
            for k in order(s, "cpu"):
                run(s, k, "cpu")
    elif sys.argv[1] == "third":
        third_run(WIDTHS[sys.argv[2]], sys.argv[3])
    elif sys.argv[1] == "gpu":
        run(WIDTHS[sys.argv[2]], sys.argv[3], "gpu")
    else:
        raise ValueError("Unregistered evaluation")
