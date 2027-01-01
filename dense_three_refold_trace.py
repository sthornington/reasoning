"""Sample pre-projection attention on the way to a decision as well as at it."""

import random
import sys
from functools import cache
from pathlib import Path

import dense_three_gqa_trace as g
from binding_portable import checksum
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = g.ROOT / "refold"
EXE, BUILD, READY = ROOT / "sample", ROOT / "native.json", ROOT / "states.json"
K = 6
SEED = 180813
SIZE = g.DEPTH * (K + 1) * g.WIDTH * 2


def samples(n, rng):
    if n <= K or n + K >= 488:
        raise ValueError("Context cannot be stratified")
    return [rng.randrange(i * (n - 1) // K, (i + 1) * (n - 1) // K) for i in range(K)]


@cache
def inputs():
    rng = random.Random(SEED)
    return [list(x) + samples(len(x), rng) for x in g.inputs()]


def program():
    text = g.program()

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed trace interface")
        text = text.replace(old, new)

    change(
        "int stage=0, depth=0, length=0;",
        "int stage=0, depth=0, length=0;\n    int sample[7]{};",
    )
    change(
        "        llama_memory_clear",
        """
        n-=6;
        check(n>6,"Missing prefix samples");
        llama_memory_clear""",
    )
    change(
        "        bridge.trace=&raw;",
        """
        for(int r=0;r<6;r++){
            int &p=bridge.sample[r];
            check(bool(std::cin>>p) && p>=r*(n-1)/6 && p<(r+1)*(n-1)/6,"Bad sample");
        }
        bridge.sample[6]=n-1;
        bridge.trace=&raw;""",
    )
    start = text.index("        ggml_backend_tensor_get(t, data_out.data()")
    end = text.index("        return true;", start)
    return (
        text[:start]
        + """
        std::array<ggml_fp16_t,size> out;
        for(int pos:state.sample){
            ggml_backend_tensor_get(t,data_out.data(),pos*sizeof(data_out),sizeof(data_out));
            for(float v:data_out) check(std::isfinite(v) && std::abs(v)<65504.f,"Invalid attention output");
            ggml_fp32_to_fp16_row(data_out.data(),out.data(),size);
            state.trace->write(reinterpret_cast<const char*>(out.data()),sizeof(out));
        }
"""
        + text[end:]
    )


def spec():
    return {
        "script": checksum(SCRIPT),
        "source": digest(program()),
        "parent": g.built(),
    }


def built(file=BUILD):
    doc = g.j.c.load(file, spec())
    if checksum(EXE) != doc["exe"] or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Changed sampler")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    src = EXE.with_suffix(".cpp")
    src.write_text(program())
    g.b.d.source.f.d.h.stage().z.RUNNER.build(src, EXE)
    g.j.c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def config():
    return {
        "build": built(),
        "endpoints": read(g.READY)["digest"],
        "base": g.config(),
        "input": digest(inputs()),
    }


def checked(file=READY):
    doc = g.j.c.load(file, config())
    path = READY.with_suffix(".bin")
    if (
        not 0 < doc["seconds"] < 7200
        or path.stat().st_size != SIZE * (g.N + len(g.REPEATS)) + g.b.STATS.size
        or checksum(path) != doc["sha"]
    ):
        raise ValueError("Damaged attention samples")
    with path.open("rb") as f:
        for j, i in enumerate(g.REPEATS, g.N):
            f.seek(i * SIZE)
            first = f.read(SIZE)
            f.seek(j * SIZE)
            if first != f.read(SIZE):
                raise ValueError("Repeated sample changed")
    return path


def capture():
    if READY.is_file():
        return checked()
    cfg = config()
    n, ref, files, v = g.word.deployment(g.word.PLUS)
    verify = g.t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = g.t.execute(
        n, files, seq + [seq[i] for i in g.REPEATS], EXE, READY, g.b.vector(v)
    )
    verify(ref, files)
    tmp.replace(READY.with_suffix(".bin"))
    g.j.c.save(
        READY,
        cfg,
        {"sha": checksum(READY.with_suffix(".bin")), "seconds": sec},
        checked,
    )
    print("Verified attention samples", g.N * (K + 1), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "group-refold-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (g.BUILD,),
    )
    yield Work(
        "group-refold-samples",
        READY,
        (*g.j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, g.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            capture()
