"""Reprocess one prompt at a time on the GPU with an independent parent replay."""

import os
import subprocess
import sys
from time import monotonic

import rule_vote_cross as cross
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, v = cross.r, cross.v
edit, phys, f = r.edit, r.phys, r.f
ROOT = cross.ROOT
EXE = ROOT / "probe-gpu"
SRC = ROOT / "probe-gpu.cpp"
ORDER = (*r.ARMS, "restore")


def source():
    body = v.SOURCE.read_text()
    for old, new in [
        (
            "mp.n_gpu_layers = 0;",
            'check(llama_supports_gpu_offload(), "GPU not linked"); mp.n_gpu_layers = 99;',
        ),
        (
            "cp.offload_kqv = cp.op_offload = false;",
            "cp.offload_kqv = cp.op_offload = true;",
        ),
        ("count <= 512", "count <= 1024"),
    ]:
        if body.count(old) != 1:
            raise ValueError("Recheck probe source")
        body = body.replace(old, new)
    return body


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown treatment")
    return ROOT / (k + ".json")


def trace(k):
    return marker(k).with_suffix(".bin")


def jobs():
    import campaign
    import rule_anchor_trial as t

    for name in ORDER:
        deps = [edit.DONE, cross.IDS, r.DONE, t.marker(edit.reset, "direct")]
        if name != "parent":
            deps.append(marker("parent"))
        if name == "restore":
            deps.extend(marker(arm) for arm in edit.ARMS)
        yield campaign.Work(
            "vote-cross-" + name,
            marker(name),
            (*t.job(edit.PARENT, "direct").command[:-3], "rule_vote_gpu.py", name),
            tuple(deps),
        )


def model(k):
    marker(k)
    return v.BASE if k in ("parent", "restore") else edit.model(k)


def panels():
    return {**phys.panels(), "cross": cross.inputs()}


def rows():
    out = [row for group in panels().values() for row in group]
    if len(out) != 776 or len({tuple(x) for _, _, x, _ in out}) != 776:
        raise ValueError("Wrong number of prompts")
    return out


def config(k):
    if SRC.read_text() != source():
        raise ValueError("Changed probe setup")
    identity = edit.config()["grid"]["identity"]
    fit = read(edit.DONE)
    return {
        "version": 1,
        "identity": identity,
        "fit": fit["digest"],
        "arm": k,
        "adapter": identity["config"]["adapter"],
        "model": identity["config"]["model"]
        if k in ("parent", "restore")
        else fit["data"]["files"][k]["model"],
        "gpu": checksum(v.runner.BUILD.BIN / "libggml-cuda.so"),
        "probe": checksum(EXE),
        "source": checksum(SRC),
        "rows": digest(rows()),
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    if (
        doc["config"] != config(k)
        or doc["trace"] != checksum(trace(k))
        or trace(k).stat().st_size != 776 * f.CAPTURE.size
        or not 0 < doc["seconds"] < float("inf")
    ):
        raise ValueError("Unknown GPU measurement")
    if k == "restore":
        checked("parent")
        if trace(k).read_bytes() != trace("parent").read_bytes():
            raise ValueError("Changed prompts on restore")
    with trace(k).open("rb") as h:
        parts = {}
        for name, group in panels().items():
            scores = []
            for _ in group:
                z = f.CAPTURE.unpack(h.read(f.CAPTURE.size))[-4:]
                f.winner(z)
                scores.append(z)
            parts[name] = scores
    return parts


def run(k):
    if not EXE.is_file():
        build()
    cfg = config(k)

    def verify():
        if (
            checksum(model(k)) != cfg["model"]
            or checksum(v.ADAPTER) != cfg["adapter"]
            or f.identity() != cfg["identity"]
        ):
            raise ValueError("Weights changed")

    verify()
    batch = rows()
    payload = (
        str(len(batch))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for _, _, x, _ in batch)
    )
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    linked = subprocess.check_output(["ldd", str(EXE)], env=env, text=True)
    if (
        "libllama.so.1 => " + str(v.layer_runtime.LIB) + " " not in linked
        or "not found" in linked
    ):
        raise ValueError("Cannot load per-layer runtime")
    tmp = trace(k).with_suffix(".partial")
    log = trace(k).with_suffix(".log")
    start = monotonic()
    with log.open("w") as file:
        subprocess.run(
            [str(EXE), str(model(k)), str(v.ADAPTER), str(tmp), str(v.THREADS)],
            input=payload,
            text=True,
            stderr=file,
            env=env,
            check=True,
        )
    seconds = monotonic() - start
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing GPU evaluation")
    verify()
    tmp.replace(trace(k))
    fresh = marker(k).with_suffix(".pending")
    write(fresh, {"config": cfg, "seconds": seconds, "trace": checksum(trace(k))})
    scores = checked(k, fresh)
    fresh.replace(marker(k))
    print(
        "Verified",
        k,
        "check and reworded",
        [len(r.grid(scores[s])["four"]) for s in v.SPLITS[1:]],
    )


if __name__ == "__main__":
    run(sys.argv[1])
