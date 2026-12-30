"""Measure five earlier positions without changing any last-position computation."""

import os
import random
import subprocess
from pathlib import Path

import dense_position_native as n
from binding_portable import checksum
from skills_probe import digest
from width_study import read

native, c = n.p.native, n.c
ROOT = n.ROOT / "sample"
SRC, EXE = ROOT / "capture.cpp", ROOT / "capture"
SEAL, SEEN = ROOT / "registration.json", ROOT / "checked.json"
BINARY = ROOT / "earlier.bin"
SEED = 381163
LAYERS = 25
WIDTH = 8448
COUNT = 5
STRIDE = LAYERS * COUNT * WIDTH * 4


def positions(lengths):
    rng = random.Random(SEED)
    result = []
    for size in lengths:
        if not 7 <= size <= 512:
            raise ValueError("Unsupported length")
        cuts = [1 + j * (size - 3) // 3 for j in range(4)]
        result.append(
            [0, *(rng.randrange(cuts[j], cuts[j + 1]) for j in range(3)), size - 2]
        )
    return result


def code():
    text = native.code()

    def insert(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise ValueError("Recheck probe")
        text = text.replace(before, after)

    insert(
        "struct Capture {",
        """struct Capture {
    int n=0;
    std::array<int,5> indices;
    std::vector<float> early=std::vector<float>(25*5*8448);
    """,
    )
    insert(
        "        float *out=tap.hidden",
        """        if (tap.observed<25) {
            check(ggml_nelements(t)==tap.n*8448,"Missing sequence");
            for (int j=0;j<5;++j) {
                float *buffer=tap.early.data()+(tap.observed*5+j)*8448;
                ggml_backend_tensor_get(t,buffer,tap.indices[j]*8448*sizeof(float),8448*sizeof(float));
                for(int m=0;m<8448;++m) check(std::isfinite(buffer[m]),"Nonfinite sample");
            }
        }
        float *out=tap.hidden""",
    )
    insert(
        "        state.count = 0;",
        """        state.n=n;
        int prev=-1;
        for (int &index:state.indices) {
            check(bool(std::cin>>index) && index>prev && index<n-1,"Bad sample");
            prev=index;
        }
        state.count = 0;""",
    )
    insert(
        "        check(state.observed==26,",
        """        raw.write(reinterpret_cast<const char *>(state.early.data()),state.early.size()*sizeof(float));
        check(state.observed==26,""",
    )
    return text


def config():
    return {
        "source": checksum(Path(__file__)),
        "native": digest(code()),
        "seed": SEED,
        "inputs": digest(positions(list(map(len, c.d.inputs())))),
        "reference": read(native.SEEN)["digest"],
        "parent": c.setup(),
    }


def sealed(file=SEAL):
    doc = c.load(file, config())
    if doc["exe"] != checksum(EXE) or SRC.read_text() != code():
        raise ValueError("Unregistered sampler")
    return doc


def build():
    if SEAL.exists():
        return sealed()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(SEAL, cfg, {"exe": checksum(EXE)}, sealed)
    print("Verified sequence sampler", flush=True)


def checked(file=SEEN):
    data = c.load(file, sealed())
    if BINARY.stat().st_size != 768 * STRIDE or checksum(BINARY) != data["states"]:
        raise ValueError("Samples changed")
    return data


def run():
    if SEEN.exists():
        return checked()
    cfg = sealed()
    native.checked()
    c.checked()
    ref = c.verify_source()
    ids = c.d.inputs()
    indices = positions(list(map(len, ids)))
    rows = list(zip(ids, indices, strict=True))
    rows.extend(rows[::64])
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x, *j])) + "\n" for x, j in rows)
    )
    raw = ROOT / "trajectory.bin"
    tmp = BINARY.with_suffix(".partial")
    log = ROOT / "capture.log"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    with log.open("wb") as out:
        subprocess.run(
            [EXE, c.BASE, c.TOOL, raw, "4"],
            env=env,
            input=payload,
            text=True,
            stderr=out,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or c.verify_source() != ref
    ):
        raise ValueError("Changed deployment")
    with (
        raw.open("rb") as src,
        c.BINARY.open("rb") as residual,
        native.BINARY.open("rb") as final,
        tmp.open("w+b") as out,
    ):
        for i in range(len(rows)):
            j = i if i < 768 else 64 * (i - 768)
            residual.seek(j * c.trace.STRIDE)
            final.seek(j * native.HIDDEN_BYTES)
            earlier = src.read(STRIDE)
            if (
                len(earlier) != STRIDE
                or src.read(native.HIDDEN_BYTES) != final.read(native.HIDDEN_BYTES)
                or src.read(c.trace.STRIDE) != residual.read(c.trace.STRIDE)
            ):
                raise ValueError("Changed final position")
            if i < 768:
                out.write(earlier)
            else:
                out.seek(j * STRIDE)
                if earlier != out.read(STRIDE):
                    raise ValueError("Changed replay")
        if src.read(1):
            raise ValueError("Trailing output")
    tmp.replace(BINARY)
    c.save(SEEN, cfg, {"states": checksum(BINARY)}, checked)
    raw.unlink()
    print("Verified 3840 earlier positions, 780 full traces and 12 replays", flush=True)


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_position_capture.py")
    yield Work("position-sampler", SEAL, (*cmd, "build"), (native.SEEN,))
    yield Work("position-training", SEEN, (*cmd, "capture"), (SEAL,))


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "capture": run}[sys.argv[1]]()
