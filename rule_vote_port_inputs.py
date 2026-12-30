"""Re-measure only the calibration prompts at the narrower physical width."""

import os
import subprocess

import rule_compact as small
import rule_vote_span as study
import rule_vote_span_inputs as large
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

f, v, gpu, tr = large.f, large.v, large.gpu, large.k.tr
PARENT = small.ARMS[0]
BASE = small.model(PARENT)
ADAPTER = small.path(PARENT)
ROOT = study.ROOT / "compact" / "capture"
DONE = ROOT / "features.json"
TRACE = ROOT / "features.bin"
RESIDUAL = ROOT / "residual.bin"
BASELINE = ROOT / "baseline.bin"
WIDTH = 6144
rows = large.rows


def offsets(batch):
    return large.offsets(batch, WIDTH)


def job():
    from campaign import Work

    return Work(
        "vote-port-inputs",
        DONE,
        (*large.job().command[:-1], "rule_vote_port_inputs.py"),
        (small.DONE, study.DONE),
    )


def sources():
    return {
        "baseline": gpu.source(),
        "residual": tr.source(),
        "features": large.source().replace("7680", str(WIDTH)),
    }


def config():
    parent = read(small.DONE)
    meta = parent["data"]["files"][PARENT]
    if meta["widths"][23] != WIDTH or any(
        (ROOT / (name + ".cpp")).read_text() != src for name, src in sources().items()
    ):
        raise ValueError("Wrong width or tap")
    return {
        "version": 1,
        "inputs": digest(rows()),
        "parent": parent["digest"],
        "adapter": meta["sha256"],
        "model": meta["model"],
        "cuda": checksum(v.runner.BUILD.BIN / "libggml-cuda.so"),
        "source": digest(sources()),
        "probe": [checksum(ROOT / name) for name in sources()],
    }


def verify(paths):
    baseline, residual, features = paths
    if (
        baseline.stat().st_size != 240 * f.CAPTURE.size
        or residual.stat().st_size != 240 * tr.STRIDE
        or len(rows()) != 240
    ):
        raise ValueError("Wrong control panel")
    with baseline.open("rb") as b, residual.open("rb") as r, features.open("rb") as x:
        for j, (pos, n) in enumerate(offsets(rows())):
            original = b.read(f.CAPTURE.size)
            f.winner(f.CAPTURE.unpack(original)[-4:])
            r.seek((j + 1) * tr.STRIDE - f.CAPTURE.size)
            x.seek(pos + n * WIDTH * 4)
            if r.read(f.CAPTURE.size) != original or x.read(f.CAPTURE.size) != original:
                raise ValueError("Instrumentation changed compact file")
        if x.read(1):
            raise ValueError("Extra calibration data")
    return [checksum(p) for p in paths]


def checked(path=None):
    doc = read(path or DONE)
    if doc["config"] != config() or doc["hashes"] != verify(
        (BASELINE, RESIDUAL, TRACE)
    ):
        raise ValueError("Changed input features")
    return doc


def run():
    small.records()
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in sources().items():
        code = ROOT / (name + ".cpp")
        code.write_text(src)
        v.runner.BUILD.build(code, ROOT / name)
    cfg = config()
    if checksum(BASE) != cfg["model"] or checksum(ADAPTER) != cfg["adapter"]:
        raise ValueError("Wrong deployment")
    batch = rows()
    lines = [
        str(len(batch)),
        *(" ".join(map(str, [len(x), *x])) for _, _, x, _ in batch),
    ]
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    paths = (BASELINE, RESIDUAL, TRACE)
    tmp = [p.with_suffix(".pending") for p in paths]
    for name, path in zip(sources(), tmp, strict=True):
        log = ROOT / (name + ".log")
        with log.open("wb") as h:
            subprocess.run(
                [str(ROOT / name), str(BASE), str(ADAPTER), str(path), str(v.THREADS)],
                input="\n".join(lines) + "\n",
                text=True,
                stderr=h,
                env=env,
                check=True,
            )
        if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
            raise ValueError("Missing offload")
    if (
        cfg != config()
        or checksum(BASE) != cfg["model"]
        or checksum(ADAPTER) != cfg["adapter"]
    ):
        raise ValueError("Changed evaluation")
    tags = verify(tmp)
    for p, out in zip(tmp, paths, strict=True):
        p.replace(out)
    pending = DONE.with_suffix(".pending")
    write(pending, {"config": cfg, "hashes": tags})
    checked(pending)
    pending.replace(DONE)
    print("Both probes matched all", len(batch), "unmodified prompts")


if __name__ == "__main__":
    run()
