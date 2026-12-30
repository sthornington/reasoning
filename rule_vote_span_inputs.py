"""Trace the FFN input to the final projection of the two-layer intervention."""

import os
import subprocess

import rule_vote_keys as k
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

gpu, v, f = k.gpu, k.v, k.f
ROOT = k.d.ROOT / "span" / "inputs"
SRC = ROOT / "features.cpp"
EXE = ROOT / "features"
TRACE = ROOT / "prefix.bin"
DONE = ROOT / "checked.json"
WIDTH = 7680


def rows():
    return k.rows()[:240]


def source():
    body = gpu.source()
    for old, new in [
        (
            "    int count = 0;",
            "    int count = 0, length = 0; std::vector<float> features;",
        ),
        (
            '    if (ask) return std::strcmp(t->name, "result_norm") == 0;',
            """
    auto &ctx = *static_cast<Capture *>(data);
    bool wanted = !std::strcmp(t->name, "ffn_swiglu-23");
    if (ask) return wanted || !std::strcmp(t->name,"result_norm");
    if (wanted) {
        check(ctx.features.empty() && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)
             && t->ne[0] == 7680 && ggml_nelements(t) == ctx.length * 7680, "Incorrect features");
        ctx.features.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, ctx.features.data(), 0, ctx.features.size()*sizeof(float));
        return true;
    }
    check(!ctx.features.empty(), "Missing FFN input");
""",
        ),
        (
            "state.count = 0;",
            "state.count = 0; state.features.clear(); state.length = n;",
        ),
        (
            "raw.write(reinterpret_cast<const char *>(state.values.data())",
            """raw.write(reinterpret_cast<const char *>(state.features.data()),state.features.size()*sizeof(float));
        raw.write(reinterpret_cast<const char *>(state.values.data())""",
        ),
    ]:
        if body.count(old) != 1:
            raise ValueError("GPU probe changed")
        body = body.replace(old, new)
    return body


def offsets(batch, width=WIDTH):
    pos = 0
    for _, _, ids, _ in batch:
        yield pos, len(ids)
        pos += len(ids) * width * 4 + f.CAPTURE.size


def verify(path):
    batch = rows()
    if len(batch) != 240 or len({tuple(x[2]) for x in batch}) != 240:
        raise ValueError("Missing training or control features")
    with path.open("rb") as stream, k.TRACE.open("rb") as original:
        for j, (pos, n) in enumerate(offsets(batch)):
            stream.seek(pos + n * WIDTH * 4)
            original.seek((j + 1) * k.STRIDE - f.CAPTURE.size)
            final = stream.read(f.CAPTURE.size)
            if len(final) != f.CAPTURE.size or final != original.read(f.CAPTURE.size):
                raise ValueError("Changed normalization or logits")
        if stream.read(1):
            raise ValueError("Extra feature data")
    return checksum(path)


def cfg():
    if SRC.read_text() != source():
        raise ValueError("Feature tap changed")
    return {
        "version": 1,
        "reference": digest(read(k.DONE)),
        "rows": digest(rows()),
        "width": WIDTH,
        "src": checksum(SRC),
        "probe": checksum(EXE),
    }


def checked(path=None):
    doc = read(path or DONE)
    k.checked()
    if doc["config"] != cfg() or doc["trace"] != verify(TRACE):
        raise ValueError("Changed feature capture")
    return doc


def job():
    from campaign import Work

    return Work(
        "vote-span-inputs",
        DONE,
        (*k.job().command[:-1], "rule_vote_span_inputs.py"),
        (k.DONE, k.swap.DONE),
    )


def run():
    k.checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)
    config = cfg()
    identity = read(k.DONE)["config"]["gpu"]["identity"]
    if identity != f.identity():
        raise ValueError("Different model")
    batch = rows()
    lines = [
        str(len(batch)),
        *(" ".join(map(str, [len(x), *x])) for _, _, x, _ in batch),
    ]
    tmp = TRACE.with_suffix(".pending")
    log = ROOT / "probe.log"
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    with log.open("wb") as h:
        subprocess.run(
            [str(EXE), str(v.BASE), str(v.ADAPTER), str(tmp), str(v.THREADS)],
            input="\n".join(lines) + "\n",
            text=True,
            stderr=h,
            env=env,
            check=True,
        )
    if (
        cfg() != config
        or identity != f.identity()
        or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
    ):
        raise ValueError("Changed feature environment")
    tag = verify(tmp)
    tmp.replace(TRACE)
    pending = DONE.with_suffix(".pending")
    write(pending, {"config": config, "trace": tag})
    checked(pending)
    pending.replace(DONE)
    print(
        "Verified",
        len(batch),
        "prompts",
        sum(len(x[2]) for x in batch),
        "positions",
        TRACE.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    run()
