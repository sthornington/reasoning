"""Record native paths through each width cut and validate replay on fixed histories."""

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import dense_stream_fold_trial as trials
from binding_portable import checksum
from width_study import read

s = trials.s
p, c, fold = s.p, s.c, trials.fold
ORDER = (trials.BEFORE, *fold.EDITS, trials.RESTORE)
ROOT = fold.ROOT / "native"
CPP = ROOT / "capture.cpp"
EXE = ROOT / "capture"
READY = ROOT / "parent.json"
STRIDE = 4 * (53 * p.WIDTH + 4)
CHECK = 256
N = 768


def marker(k, arm):
    if k not in fold.LAYOUTS or arm not in ORDER:
        raise ValueError("Unexpected path")
    return ROOT / (k + "-" + arm + ".json")


def source():
    text = c.trace.source()
    old = "constexpr int dim = 3072,"
    if (
        text.count(old) != 1
        or text != c.trace.SRC.read_text()
        or text.count("llama_model_n_layer(model) == 26") != 1
    ):
        raise ValueError("Changed parent tap")
    return text.replace(old, f"constexpr int dim = {p.WIDTH},").replace(
        "llama_model_n_layer(model) == 26",
        "llama_model_n_layer(model) == 26 && llama_model_n_embd(model)==dim",
    )


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    CPP.write_text(source())
    c.trace.v.runner.BUILD.build(CPP, EXE)


def settings():
    if CPP.read_text() != source():
        raise ValueError("Changed tap")
    return {
        "driver": checksum(Path(__file__)),
        "capture": checksum(CPP),
        "program": checksum(EXE),
        "original": read(c.SEEN)["digest"],
        "model": read(c.SEEN)["config"]["reference"]["model"],
        "inputs": c.d.PIN,
        "parent_runner": checksum(c.trace.EXE),
    }


def ready(file=READY):
    data = c.load(file, settings())
    if data["size"] != CHECK * c.trace.STRIDE or len(data["sha256"]) != 64:
        raise ValueError("Incomplete parent check")
    return data


def parent():
    import hashlib

    if READY.exists():
        return ready()
    c.checked()
    cfg = c.verify_source()
    build()
    path = READY.with_suffix(".bin")
    c.d.capture_file(
        c.BASE, cfg["model"], c.d.inputs(), path, adapter=c.TOOL, held=True
    )
    saved = hashlib.sha256()
    with c.BINARY.open("rb") as f:
        f.seek((N - CHECK) * c.trace.STRIDE)
        for chunk in iter(lambda: f.read(1 << 20), b""):
            saved.update(chunk)
    if (
        path.stat().st_size != CHECK * c.trace.STRIDE
        or checksum(path) != saved.hexdigest()
    ):
        raise ValueError("Intact trajectories changed")
    c.save(
        READY,
        settings(),
        {"size": path.stat().st_size, "sha256": saved.hexdigest()},
        ready,
    )
    print("Verified 256 parent trajectories", flush=True)


def cfg(k, arm):
    ready()
    info = trials.config(k, arm, s.TOOLS)
    return {
        **settings(),
        "ready": read(READY)["digest"],
        "trial": read(trials.marker(k, arm, s.TOOLS))["digest"],
        "cut": k,
        "fit": arm,
        "files": [info["model"], info["adapter"]],
    }


def winner(scores):
    yes, no, other, logit = scores
    if (
        not all(math.isfinite(q) for q in scores)
        or other not in range(131072)
        or other in (57445, 14089)
    ):
        raise ValueError("Invalid vocabulary scores")
    return -max((yes, -57445), (no, -14089), (logit, -int(other)))[1]


def winners(path, stride, offset):
    with path.open("rb") as f:
        out = []
        for i in range(offset, offset + CHECK):
            f.seek((i + 1) * stride - 16)
            out.append(winner(struct.unpack("<4f", f.read(16))))
    return out


def checked(k, arm, file=None, *, verify=True):
    dest = marker(k, arm)
    data = c.load(file or dest, cfg(k, arm))
    raw = dest.with_suffix(".bin")
    if (
        raw.stat().st_size != N * STRIDE
        or len(data["sha256"]) != 64
        or not 0 <= data["matched"] <= CHECK
        or data["repeats"] != 12
    ):
        raise ValueError("Incomplete capture")
    if verify:
        if checksum(raw) != data["sha256"]:
            raise ValueError("Changed student path")
        first = winners(c.BINARY, c.trace.STRIDE, N - CHECK)
        second = winners(raw, STRIDE, N - CHECK)
        if sum(i == j for i, j in zip(first, second, strict=True)) != data["matched"]:
            raise ValueError("Changed vocabulary agreement")
    if arm in (fold.ZERO, trials.RESTORE) and data != checked(
        k, trials.BEFORE, verify=False
    ):
        raise ValueError("Changed replay")
    return data


def repeats(tmp, n, stride):
    if n % 64 or tmp.stat().st_size != (n + n // 64) * stride:
        raise ValueError("Incomplete observations")
    with tmp.open("r+b") as f:
        for j in range(n // 64):
            f.seek(64 * j * stride)
            v = f.read(stride)
            f.seek((n + j) * stride)
            if v != f.read(stride):
                raise ValueError("A repeated history changed")
        f.truncate(n * stride)


def run(k, arm):
    dest = marker(k, arm)
    if dest.exists():
        return checked(k, arm)
    trials.stage(k).checked(arm, s.TOOLS)
    trials.verify(k, arm)
    spec = cfg(k, arm)
    ids = c.d.inputs()
    inputs = ids + ids[::64]
    if len(ids) != N:
        raise ValueError("Changed population")
    payload = (
        str(len(inputs))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in inputs)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    temp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    with log.open("wb") as f:
        subprocess.run(
            [EXE, *trials.paths(k, arm), temp, "4"],
            env=env,
            stderr=f,
            input=payload,
            text=True,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Incomplete model offload")
    repeats(temp, N, STRIDE)
    trials.verify(k, arm)
    a = winners(c.BINARY, c.trace.STRIDE, N - CHECK)
    b = winners(temp, STRIDE, N - CHECK)
    result = {
        "sha256": checksum(temp),
        "matched": sum(i == j for i, j in zip(a, b, strict=True)),
        "repeats": len(inputs) - len(ids),
    }
    temp.replace(dest.with_suffix(".bin"))
    c.save(dest, spec, result, lambda path: checked(k, arm, path))
    print("Native path verified", k, arm, result["matched"], flush=True)


def jobs():
    from campaign import Work

    prefix = c.d.job().command[:-2]
    yield Work(
        "stream-path-parent",
        READY,
        (*prefix, "dense_stream_path.py", "parent"),
        (c.SEEN, p.DONE, c.d.FIT),
    )
    for arm in ORDER:
        for k in fold.LAYOUTS:
            needs = [
                READY,
                trials.marker(k, arm, s.TOOLS),
                trials.marker(k, trials.RESTORE, s.TOOLS),
            ]
            if arm != trials.BEFORE:
                needs.append(marker(k, trials.BEFORE))
            if arm not in (trials.BEFORE, fold.ZERO):
                needs.append(marker(k, fold.ZERO))
            if arm == trials.RESTORE:
                needs.extend(marker(k, m) for m in fold.EDITS[1:])
            yield Work(
                "stream-path-" + k + "-" + arm,
                marker(k, arm),
                (*prefix, "dense_stream_path.py", k, arm),
                tuple(dict.fromkeys(needs)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["parent"]:
            parent()
        else:
            run(*sys.argv[1:])
