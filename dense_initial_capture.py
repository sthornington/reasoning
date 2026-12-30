"""Measure block 2 inputs in the compact model as actually deployed."""

import os
import subprocess
from pathlib import Path

import dense_position_capture as earlier
from binding_portable import checksum
from skills_probe import digest
from width_study import read

n = earlier.n
e, c, p = n.e, n.c, n.p
ROOT = n.ROOT / "initial"
SRC, EXE, SEAL = ROOT / "initial.cpp", ROOT / "initial", ROOT / "probe.json"
WIDTH = p.f.WIDTH
SAMPLES = earlier.COUNT + 1
SIZE = SAMPLES * WIDTH * 4


def marker(k):
    if k not in e.LAYOUTS:
        raise ValueError("Unknown layout")
    return ROOT / (k + ".json")


def code():
    text = c.trace.source()

    def insert(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise ValueError("Recheck native reader")
        text = text.replace(before, after)

    insert(
        "struct Capture {",
        """struct Capture {
    int n=0;
    bool seen=false;
    std::array<int,6> indices;
    std::vector<float> hidden=std::vector<float>(6*WIDTH);""",
    )
    old = '    if (ask) return match || !std::strcmp(t->name, "result_norm");'
    insert(
        old,
        """    bool ff=!std::strcmp(t->name,"ffn_swiglu-2");
    if (ask) return match || ff || !std::strcmp(t->name, "result_norm");
    if (ff) {
        check(!tap.seen && s==5 && t->type==GGML_TYPE_F32 && t->ne[0]==WIDTH &&
              ggml_nelements(t)==tap.n*WIDTH && ggml_is_contiguous(t),"Bad SwiGLU");
        for (int j=0;j<6;++j) {
            float *out=tap.hidden.data()+j*WIDTH;
            ggml_backend_tensor_get(t,out,tap.indices[j]*WIDTH*sizeof(float),WIDTH*sizeof(float));
            for(int i=0;i<WIDTH;++i) check(std::isfinite(out[i]),"Nonfinite sample");
        }
        tap.seen=true;
        return true;
    }""",
    )
    insert(
        "        state.count = 0;",
        """        state.n=n;
        state.seen=false;
        int prev=-1;
        for(int &i:state.indices) {
            check(bool(std::cin>>i) && prev<i && i<n,"Invalid sample");
            prev=i;
        }
        check(state.indices[0]==0 && prev==n-1,"Missing endpoints");
        state.count = 0;""",
    )
    old = "        raw.write(reinterpret_cast<const char *>(state.last.data())"
    insert(
        old,
        """        check(state.seen,"No down input");
        raw.write(reinterpret_cast<const char *>(state.hidden.data()),state.hidden.size()*sizeof(float));
"""
        + old,
    )
    return text.replace("WIDTH", str(WIDTH))


def rows():
    x = c.d.inputs()
    if len(x) != 768 or {a[0] for a in x} != {1}:
        raise ValueError("Unexpected initial token")
    indices = earlier.positions(list(map(len, x)))
    return [[len(a), *a, *idx, len(a) - 1] for a, idx in zip(x, indices, strict=True)]


def setup():
    return {
        "driver": checksum(Path(__file__)),
        "code": digest(code()),
        "rows": digest(rows()),
        "cuts": read(p.DONE)["digest"],
    }


def sealed(path=SEAL):
    data = c.load(path, setup())
    if SRC.read_text() != code() or checksum(EXE) != data["exe"]:
        raise ValueError("Changed probe")
    return data


def build():
    if SEAL.exists():
        return sealed()
    ROOT.mkdir(exist_ok=True, parents=True)
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(SEAL, setup(), {"exe": checksum(EXE)}, sealed)


def config(k):
    return {
        **sealed(),
        "layout": k,
        "model": list(n.identity(k, n.ON)),
        "replay": read(n.marker(k, n.ON))["digest"],
    }


def checked(k, file=None):
    dest = marker(k)
    data = c.load(file or dest, config(k))
    raw = dest.with_suffix(".bin")
    if raw.stat().st_size != 768 * SIZE or checksum(raw) != data["states"]:
        raise ValueError("Invalid capture")
    return data


def run(k):
    dest = marker(k)
    if dest.exists():
        return checked(k)
    cfg = config(k)
    n.checked(k, n.ON)
    p.verify(k)
    batch = rows()
    batch.extend(batch[::64])
    payload = (
        str(len(batch)) + "\n" + "".join(" ".join(map(str, r)) + "\n" for r in batch)
    )
    log = dest.with_suffix(".log")
    tmp = dest.with_suffix(".partial")
    raw = dest.with_suffix(".raw")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as fp:
        subprocess.run(
            [EXE, *p.paths(k), raw, "4"],
            env=env,
            stderr=fp,
            input=payload,
            text=True,
            check=True,
        )
    if b"offloaded 27/27 layers to GPU" not in log.read_bytes():
        raise ValueError("Missing GPU")
    p.verify(k)
    with (
        raw.open("rb") as src,
        tmp.open("w+b") as out,
        n.marker(k, n.ON).with_suffix(".bin").open("rb") as comparison,
    ):
        repeated = {}
        for j in range(len(batch)):
            x = src.read(SIZE)
            y = src.read(n.STRIDE)
            if len(x) != SIZE or len(y) != n.STRIDE:
                raise ValueError("Missing states")
            if j < 768:
                out.write(x)
                if j % 64 == 0:
                    repeated[j] = x + y
                if j >= 512 and y != comparison.read(n.STRIDE):
                    raise ValueError("Changed final computation")
            elif x + y != repeated[(j - 768) * 64]:
                raise ValueError("Replay changed")
        if src.read(1):
            raise ValueError("Extra samples")
    tmp.replace(dest.with_suffix(".bin"))
    c.save(
        dest,
        cfg,
        {"states": checksum(dest.with_suffix(".bin"))},
        lambda path: checked(k, path),
    )
    raw.unlink()
    print("Verified", k, "256 traces, 12 replays and 4608 activations", flush=True)


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_initial_capture.py")
    yield Work("initial-prepare", SEAL, (*cmd, "build"), (p.DONE,))
    prev = SEAL
    for k in e.LAYOUTS:
        yield Work(
            "initial-sample-" + k, marker(k), (*cmd, k), (prev, n.marker(k, n.RESET))
        )
        prev = marker(k)


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
