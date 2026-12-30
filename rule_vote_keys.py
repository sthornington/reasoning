"""Read paired attention inputs without changing a single measured verdict."""

import os
import subprocess

import rule_vote_swap as swap
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

d, tr, gpu, v, f = swap.d, swap.tr, swap.gpu, swap.v, swap.f
ROOT = d.ROOT / "keys"
SRC = ROOT / "keys.cpp"
EXE = ROOT / "keys"
TRACE = ROOT / "input.bin"
DONE = ROOT / "keys.json"
SITES = (7, 23)
WIDTH = 4096
STRIDE = f.CAPTURE.size + len(SITES) * 2 * WIDTH * 4


def source():
    text = gpu.source()
    changes = [
        (
            "int count = 0;",
            "int count = 0, next = 0; std::array<std::array<float,8192>,2> features;",
        ),
        (
            '    if (ask) return std::strcmp(t->name, "result_norm") == 0;',
            """
    auto &key = *static_cast<Capture *>(data);
    const int slot=key.next;
    bool wanted=slot<2 && !std::strcmp(t->name,slot==0 ? "kqv_out-7" : "kqv_out-23");
    if(ask) return wanted || !std::strcmp(t->name,"result_norm");
    if(wanted) {
        check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0]==4096 &&
              ggml_nelements(t)>=8192, "Unexpected attention feature shape");
        ggml_backend_tensor_get(t,key.features[slot].data(),(ggml_nelements(t)-8192)*sizeof(float),8192*sizeof(float));
        ++key.next;
        return true;
    }
    check(key.next==2,"Incomplete attention input trace");
    """,
        ),
        ("state.count = 0;", "state.count = 0; state.next = 0;"),
        (
            "raw.write(reinterpret_cast<const char *>(state.values.data())",
            """raw.write(reinterpret_cast<const char *>(state.features.data()),sizeof(state.features));
        raw.write(reinterpret_cast<const char *>(state.values.data())""",
        ),
    ]
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("Recheck attention instrumentation")
        text = text.replace(old, new)
    return text


def rows():
    examples = tr.cross.inputs()
    controls = v.inputs()[24:48]
    if any(x[0] != "select" or x[1] not in v.CONTEXTS[2:] for x in controls):
        raise ValueError("Wrong opening controls")
    return examples[:216] + controls + examples[216:]


def cfg():
    if SRC.read_text() != source() or read(d.DONE)["data"]["selection"][0][1:3] != [
        46,
        14,
    ]:
        raise ValueError("Changed sites")
    return {
        "version": 1,
        "gpu": gpu.config("parent"),
        "inputs": digest(rows()),
        "selection": read(d.DONE)["digest"],
        "sites": list(SITES),
        "probe": checksum(EXE),
        "source": checksum(SRC),
    }


def validate(path):
    parent = gpu.trace("parent").read_bytes()[-432 * f.CAPTURE.size :]
    if path.stat().st_size != 456 * STRIDE:
        raise ValueError("Wrong sample count")
    with path.open("rb") as stream:
        for i in range(456):
            stream.seek((i + 1) * STRIDE - f.CAPTURE.size)
            raw = stream.read(f.CAPTURE.size)
            if 216 <= i < 240:
                f.winner(f.CAPTURE.unpack(raw)[-4:])
            else:
                start = (i - int(i >= 240) * 24) * f.CAPTURE.size
                if raw != parent[start : start + f.CAPTURE.size]:
                    raise ValueError("Changed verdict during feature capture")
    return checksum(path)


def checked():
    data = read(DONE)
    if data["config"] != cfg() or data["trace"] != validate(TRACE):
        raise ValueError("Invalid input capture")
    return data


def job():
    from campaign import Work

    return Work(
        "vote-attention-keys",
        DONE,
        (*swap.job().command[:-1], "rule_vote_keys.py"),
        (d.DONE, gpu.marker("restore")),
    )


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    v.runner.BUILD.build(SRC, EXE)


def run():
    gpu.checked("restore")
    d.checked()
    build()
    config = cfg()
    if f.identity() != config["gpu"]["identity"]:
        raise ValueError("Different model")
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(v.layer_runtime.DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    tmp = TRACE.with_suffix(".partial")
    log = ROOT / "probe.log"
    batch = rows()
    payload = (
        str(len(batch))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for _, _, x, _ in batch)
    )
    with log.open("wb") as h:
        subprocess.run(
            [str(EXE), str(v.BASE), str(v.ADAPTER), str(tmp), str(v.THREADS)],
            text=True,
            input=payload,
            env=env,
            stderr=h,
            check=True,
        )
    if (
        cfg() != config
        or f.identity() != config["gpu"]["identity"]
        or b"offloaded 27/27 layers to GPU" not in log.read_bytes()
    ):
        raise ValueError("Export, source or device changed")
    tag = validate(tmp)
    tmp.replace(TRACE)
    write(DONE, {"config": config, "trace": tag})
    checked()
    print("Verified 432 unchanged probes and 24 additional openings")


if __name__ == "__main__":
    run()
