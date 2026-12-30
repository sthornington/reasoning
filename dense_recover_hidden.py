"""Replay all residuals while measuring the native inputs to the down matrices."""

import os
import subprocess
from pathlib import Path

import dense_recover_capture as c
from binding_portable import checksum
from skills_probe import digest

ROOT = c.ROOT
SEEN = ROOT / "hidden.json"
SRC = ROOT / "measure.cpp"
EXE = ROOT / "measure"
BINARY = SEEN.with_suffix(".bin")
HIDDEN_BYTES = 26 * 8448 * 4


def code():
    text = c.trace.source()
    old = '    if (ask) return match || !std::strcmp(t->name, "result_norm");'
    if text.count(old) != 1:
        raise ValueError("Check native reader")
    text = text.replace(
        "struct Capture {",
        "struct Capture { int observed=0; std::array<float,26*8448> hidden;",
    )
    text = text.replace(
        old,
        """    bool ff=tap.observed<26 && t->name=="ffn_swiglu-"+std::to_string(tap.observed);
    if (ask) return match || ff || !std::strcmp(t->name, "result_norm");
    if (ff) {
        check(s==2*tap.observed+1 && t->type==GGML_TYPE_F32 &&
              t->ne[0]==8448 && ggml_is_contiguous(t),"Unexpected activation");
        float *out=tap.hidden.data()+8448*tap.observed++;
        ggml_backend_tensor_get(t,out,(ggml_nelements(t)-8448)*sizeof(float),8448*sizeof(float));
        for(int i=0;i<8448;++i) check(std::isfinite(out[i]),"Nonfinite channel");
        return true;
    }""",
    )
    return text.replace(
        "state.site = 0;", "state.site = 0; state.observed = 0;"
    ).replace(
        "        raw.write(reinterpret_cast<const char *>(state.last.data())",
        """        check(state.observed==26,"Missing channel input");
        raw.write(reinterpret_cast<const char *>(state.hidden.data()), sizeof(state.hidden));
        raw.write(reinterpret_cast<const char *>(state.last.data())""",
    )


def config():
    return {
        "program": checksum(Path(__file__)),
        "native": digest(code()),
        "reference": c.setup(),
        "trace": c.read(c.SEEN)["digest"],
    }


def checked(file=SEEN):
    data = c.load(file, config())
    if (
        data["exe"] != checksum(EXE)
        or code() != SRC.read_text()
        or BINARY.stat().st_size != 768 * HIDDEN_BYTES
        or data["binary"] != checksum(BINARY)
    ):
        raise ValueError("Invalid channel measurements")
    return data


def run():
    if SEEN.exists():
        return checked()
    c.checked()
    ref = c.verify_source()
    cfg = config()
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    ids = c.d.inputs()
    rows = ids + ids[::64]
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in rows)
    )
    tmp = BINARY.with_suffix(".partial")
    log = BINARY.with_suffix(".log")
    raw = ROOT / "with-residuals.bin"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as err:
        subprocess.run(
            [EXE, c.BASE, c.TOOL, raw, "4"],
            env=env,
            stderr=err,
            input=payload,
            text=True,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or c.verify_source() != ref
    ):
        raise ValueError("Different deployment")
    with raw.open("rb") as src, c.BINARY.open("rb") as baseline, tmp.open("w+b") as out:
        for i in range(len(rows)):
            j = i if i < 768 else (i - 768) * 64
            baseline.seek(j * c.trace.STRIDE)
            data = src.read(HIDDEN_BYTES)
            if len(data) != HIDDEN_BYTES or src.read(c.trace.STRIDE) != baseline.read(
                c.trace.STRIDE
            ):
                raise ValueError(f"Residual changed at {i}")
            if i < 768:
                out.write(data)
            else:
                out.seek(j * HIDDEN_BYTES)
                if data != out.read(HIDDEN_BYTES):
                    raise ValueError("Hidden state changed")
        if src.read(1):
            raise ValueError("Unexpected payload")
    tmp.replace(BINARY)
    c.save(SEEN, cfg, {"binary": checksum(BINARY), "exe": checksum(EXE)}, checked)
    raw.unlink()
    print("Verified 780 residual replays and 12 channel replays", flush=True)


def job():
    from campaign import Work

    return Work(
        "recoverable-hidden",
        SEEN,
        (*c.d.job().command[:-2], "dense_recover_hidden.py"),
        (c.SEEN,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
