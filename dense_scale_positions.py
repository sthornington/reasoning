"""Matched native CPU replay at six locations and at the intact tail boundary."""

import os
import random
import subprocess
import sys
from functools import cache
from pathlib import Path
from time import monotonic

import dense_scale_pack as d
from binding_portable import checksum
from skills_probe import digest

f, j, c, r = d.f, d.j, d.c, d.r
s = f.s
ROOT = f.ROOT / "positions"
SCRIPT = Path(__file__)
EXE = ROOT / "sample"
BUILD = EXE.with_suffix(".json")
FIT = "train"
HELD = "check"
SPLITS = (FIT, HELD)
SEED = 812369
N = 96
WIDTH = f.W
STEPS = 6
DUP = (0, 25, 48, 85)
RUNTIME = c.base.native.c.trace.v.layer_runtime.DEST
RUNNER = c.trace.t.c.trace.v.runner.BUILD


def marker(split):
    if split not in SPLITS:
        raise ValueError("Unknown sample")
    return ROOT / (split + ".json")


def locations(a, b):
    if len(a) != len(b) or a == b:
        raise ValueError("Unmatched pair")
    edits = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    pos = [
        0,
        edits[0] // 2,
        edits[0],
        (edits[-1] + len(a) - 2) // 2,
        len(a) - 2,
        len(a) - 1,
    ]
    if sorted(set(pos)) != pos or a[0] != b[0]:
        raise ValueError("Unusable contrast")
    return pos


@cache
def samples(split):
    marker(split)
    held = split == HELD
    key = s.TEST if held else s.TRAIN
    q = s.study()[key]
    seq = r.origin.inputs()[key]
    pairs = f.pairs.partners(q)
    groups = sorted({x.group for x in q})
    rng = random.Random(SEED + held)
    out = []
    for g in rng.sample(groups, 24):
        i = rng.choice([k for k, x in enumerate(q) if x.group == g and not x.side])
        out.append((seq[i], seq[pairs[i]]))
    steps = f.steps.d.checked()
    for name in range(12 * held, 12 * held + 12):
        for obs in (0, 1):
            i = name * 32 + 16 + 8 * ((name + obs) % 2) + obs
            out.append((steps[i][0], steps[i + 2][0]))
    if len(out) != N // 2 or len({tuple(x) for pair in out for x in pair}) != N:
        raise ValueError("Missing input")
    return [(x, locations(a, b)) for a, b in out for x in (a, b)]


def cpu_source():
    text = c.trace.source().replace(
        "constexpr int dim = 3072,", f"constexpr int dim = {WIDTH},"
    )
    for x, y in [
        (
            'check(llama_supports_gpu_offload(), "GPU not linked"); mp.n_gpu_layers = 99;',
            "mp.n_gpu_layers = 0;",
        ),
        (
            "cp.offload_kqv = cp.op_offload = true;",
            "cp.offload_kqv = cp.op_offload = false;",
        ),
    ]:
        if text.count(x) != 1:
            raise ValueError("Check CPU runner")
        text = text.replace(x, y)
    return text


def source():
    text = cpu_source()
    for x, y in [
        (
            "struct Capture {",
            """struct Capture {
        std::ofstream *out; int n = 0; std::array<int,6> idx;
        std::vector<float> cols;
    """,
        ),
        (
            "        tap.site++;",
            """        if ((s%2==0 && s<46) || s==45) {
            check(ggml_nelements(t)==dim*tap.n,"Expected every position");
            tap.cols.resize(dim*tap.n);
            ggml_backend_tensor_get(t,tap.cols.data(),0,tap.cols.size()*sizeof(float));
            for(auto v:tap.cols) check(std::isfinite(v),"Invalid activation");
            if (s==45) tap.out->write(reinterpret_cast<const char *>(tap.cols.data()),tap.cols.size()*sizeof(float));
            else for(auto i:tap.idx) tap.out->write(reinterpret_cast<const char *>(tap.cols.data()+dim*i),dim*sizeof(float));
        }
        tap.site++;""",
        ),
        (
            "        state.count = 0;",
            """        state.n=n; state.out=&raw;
        for(int &i:state.idx) check(bool(std::cin>>i) && i>=0 && i<n,"Invalid location");
        state.count = 0;""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
    ]:
        if text.count(x) != 1:
            raise ValueError("Unexpected native layout")
        text = text.replace(x, y)
    return text


def env():
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "LD_LIBRARY_PATH": str(RUNTIME)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }


def stamp():
    return {
        "source": digest(source()),
        "script": checksum(SCRIPT),
        "runtime": checksum(RUNTIME / "libllama.so.1"),
        "compiler": checksum(Path(RUNNER.__file__)),
    }


def built(file=BUILD):
    data = j.c.load(file, stamp())
    if checksum(EXE) != data["sha"]:
        raise ValueError("Modified executable")
    return data


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    RUNNER.build(cpp, EXE)
    j.c.save(BUILD, stamp(), {"sha": checksum(EXE)}, built)


def cfg(split):
    return {
        "runner": built(),
        "script": checksum(SCRIPT),
        "sample": digest(samples(split)),
        "split": split,
        "model": r.deployment(c.BASE)[1],
    }


def inputs(split):
    items = samples(split)
    return items + [items[i] for i in DUP]


def stride(n):
    return (len(f.LAYERS) * STEPS + n) * WIDTH * 4 + c.trace.REC.size


def blocks(split):
    pos = 0
    for seq, _ in inputs(split):
        length = stride(len(seq))
        yield pos, length
        pos += length


def validate(file, split):
    records = []
    with file.open("rb") as h:
        for i, (start, length) in enumerate(blocks(split)):
            raw = h.read(length)
            if len(raw) != length:
                raise ValueError("Truncated capture")
            row = list(c.trace.REC.unpack(raw[-c.trace.REC.size :]))
            c.trace.winner(row)
            if i < N:
                records.append(row)
            else:
                h.seek(list(blocks(split))[DUP[i - N]][0])
                if h.read(length) != raw:
                    raise ValueError("Duplicate did not match")
                h.seek(start + length)
        if h.read(1):
            raise ValueError("Extra native data")
    return records


def checked(split, file=None, verify=False):
    doc = j.c.load(file or marker(split), cfg(split))
    raw = marker(split).with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 7200
        or len(doc["rows"]) != N
        or raw.stat().st_size != sum(v for _, v in blocks(split))
    ):
        raise ValueError("Invalid replay")
    if verify and (checksum(raw) != doc["sha"] or validate(raw, split) != doc["rows"]):
        raise ValueError("Changed activation")
    return doc


def run(split):
    build()
    path = marker(split)
    if path.is_file():
        return checked(split, verify=True)
    cfg0 = cfg(split)
    _, ref, paths = r.deployment(c.BASE)
    r.t.a.verify(ref, paths)
    tmp = path.with_suffix(".partial")
    items = inputs(split)
    content = [
        str(len(items)),
        *[" ".join(map(str, [len(x), *x, *ix])) for x, ix in items],
    ]
    start = monotonic()
    with path.with_suffix(".log").open("wb") as h:
        subprocess.run(
            [EXE, *paths, tmp, "6"],
            input="\n".join(content) + "\n",
            text=True,
            stderr=h,
            env=env(),
            check=True,
        )
    sec = monotonic() - start
    data = {"seconds": sec, "rows": validate(tmp, split), "sha": checksum(tmp)}
    r.t.a.verify(ref, paths)
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg0, data, lambda file: checked(split, file, True))
    print("Verified CPU sample", split, len(items), round(sec, 2), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
