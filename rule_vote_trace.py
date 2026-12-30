"""Capture the residual at the last prompt position after each attention and MLP."""

import os
import subprocess

import rule_vote_gpu as gpu
from binding_portable import checksum
from inquiry import write
from width_study import read

v, f, cross = gpu.v, gpu.f, gpu.cross
ROOT = gpu.ROOT / "depth"
EXE = ROOT / "trace"
SRC = ROOT / "trace.cpp"
TRACE = ROOT / "residual.bin"
DONE = ROOT / "trace.json"
STRIDE = 52 * f.VECTOR.size + f.CAPTURE.size


def source():
    text = gpu.source().replace(
        "int count = 0;",
        "int count = 0; int site = 0; std::array<std::array<float, dim>, 52> last;",
    )
    text = text.replace(
        '    if (ask) return std::strcmp(t->name, "result_norm") == 0;',
        """
    auto &tap = *static_cast<Capture *>(data);
    int s = tap.site;
    std::string target = std::string(s % 2 ? "l_out-" : "ffn_inp-") + std::to_string(s/2);
    bool match = s<52 && target==t->name;
    if (ask) return match || !std::strcmp(t->name, "result_norm");
    if (match) {
        check(t->type==GGML_TYPE_F32 && t->ne[0]==dim && ggml_is_contiguous(t), "Bad residual");
        ggml_backend_tensor_get(t, tap.last[s].data(), (ggml_nelements(t)-dim)*sizeof(float), dim*sizeof(float));
        tap.site++;
        return true;
    }
    if(s!=52) std::cerr<<"Missing boundary "<<s<<std::endl;
    check(s==52,"Incomplete residual");
    """,
    )
    text = text.replace("state.count = 0;", "state.count = 0; state.site = 0;")
    return text.replace(
        "raw.write(reinterpret_cast<const char *>(state.values.data())",
        """raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));
        raw.write(reinterpret_cast<const char *>(state.values.data())""",
    )


def cfg():
    return {
        "version": 1,
        "parent": gpu.config("parent"),
        "cross": cross.PIN,
        "src": checksum(SRC),
        "exe": checksum(EXE),
    }


def verify(path):
    original = gpu.trace("parent").read_bytes()[-432 * f.CAPTURE.size :]
    if path.stat().st_size != 432 * STRIDE:
        raise ValueError("Truncated trace")
    with path.open("rb") as h:
        for i in range(432):
            h.seek((i + 1) * STRIDE - f.CAPTURE.size)
            if (
                h.read(f.CAPTURE.size)
                != original[i * f.CAPTURE.size : (i + 1) * f.CAPTURE.size]
            ):
                raise ValueError("Observer changed logits or normalization")
    return checksum(path)


def checked():
    doc = read(DONE)
    if (
        doc["config"] != cfg()
        or SRC.read_text() != source()
        or doc["trace"] != verify(TRACE)
    ):
        raise ValueError("Changed trace or source")
    return doc


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    gpu.checked("restore")
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)
    old = cfg()
    if f.identity() != old["parent"]["identity"]:
        raise ValueError("Weights changed")
    data = cross.inputs()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    payload = (
        str(len(data))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for _, _, x, _ in data)
    )
    tmp = TRACE.with_suffix(".partial")
    log = ROOT / "probe.log"
    with log.open("wb") as err:
        subprocess.run(
            [str(EXE), str(v.BASE), str(v.ADAPTER), str(tmp), str(v.THREADS)],
            input=payload,
            text=True,
            env=env,
            stderr=err,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or cfg() != old
        or f.identity() != old["parent"]["identity"]
    ):
        raise ValueError("Changed runtime")
    tag = verify(tmp)
    tmp.replace(TRACE)
    write(DONE, {"config": old, "trace": tag})
    checked()
    print("Reproduced 432 activations and verdicts", flush=True)


if __name__ == "__main__":
    run()
