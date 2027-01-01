"""Record complete evidence states at fixed depths before a single-token decision."""

import sys
from pathlib import Path

import dense_three_address as pairs
import dense_three_format as word
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p = pairs.paths
b, t, j = p.b, p.t, p.j
SCRIPT = Path(__file__)
ROOT = pairs.ROOT
BUILD = ROOT / "build.json"
EXE = ROOT / "observe"
READY = ROOT / "states.json"
LAYERS = (0, 3, 6, 9, 12, 13)
WIDTH = 2816
REPEATS = (0, 11, 39, 74, 113, 143)


def program():
    text = p.d.program(7)

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed decoder")
        text = text.replace(old, new)

    change(
        "    int stage=0;",
        """
    std::ofstream *trace=nullptr;
    int stage=0,depth=0,length=0;""",
    )
    sites = ",".join(f'"l_out-{k}"' for k in LAYERS)
    change(
        "    if(ask) return read || feature || write;",
        """
    static constexpr const char *names[]={"""
        + sites
        + """};
    for(int i=0;i<6;i++) if(!std::strcmp(t->name,names[i])) {
        if(ask) return true;
        auto &state=*static_cast<Bridge*>(data);
        int count=width*state.length;
        check(state.depth++==i && t->ne[0]==width && ggml_nelements(t)==count &&
              t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Unexpected context");
        std::vector<float> r(count);
        std::vector<ggml_fp16_t> packed(count);
        ggml_backend_tensor_get(t,r.data(),0,count*sizeof(float));
        for(float v:r) check(std::isfinite(v) && std::abs(v)<65504.f,"Invalid state");
        ggml_fp32_to_fp16_row(r.data(),packed.data(),count);
        state.trace->write(reinterpret_cast<const char*>(packed.data()),count*2);
        return true;
    }
    if(ask) return read || feature || write;""",
    )
    change(
        "        bridge.stage=0;",
        "        bridge.trace=&raw; bridge.depth=0; bridge.length=n; bridge.stage=0;",
    )
    change("bridge.stage==3", "bridge.stage==3 && bridge.depth==6")
    start = text.index("        float data[]={bridge.rms")
    end = text.index("        check(bool(raw)", start)
    return text[:start] + text[end:]


def spec():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(program()),
        "base": p.d.built(),
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    if checksum(EXE) != doc["exe"] or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Changed native program")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    source = EXE.with_suffix(".cpp")
    source.write_text(program())
    b.d.source.f.d.h.stage().z.RUNNER.build(source, EXE)
    j.c.save(BUILD, cfg, {"exe": checksum(EXE)}, built)


def config():
    _, ref, _, v = word.deployment(word.PLUS)
    return {
        "native": built(),
        "file": ref,
        "vector": b.checked_files()["vectors"][v],
        "panel": read(pairs.READY)["digest"],
        "input": digest(pairs.checked()),
    }


def spans(seq):
    sizes = [len(q) * WIDTH * 2 * len(LAYERS) for q in seq]
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    return list(zip(bounds[:-1], sizes, strict=True))


def checked(file=READY):
    doc = j.c.load(file, config())
    path = READY.with_suffix(".bin")
    seq = pairs.checked()
    offsets = spans(seq + [seq[i] for i in REPEATS])
    if (
        checksum(path) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
        or path.stat().st_size != sum(offsets[-1]) + b.STATS.size
    ):
        raise ValueError("Changed state capture")
    with path.open("rb") as h:

        def block(i):
            start, size = offsets[i]
            h.seek(start)
            return h.read(size)

        for k, i in enumerate(REPEATS, len(seq)):
            if block(k) != block(i):
                raise ValueError("Repeated states changed")
    return path


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, v = word.deployment(word.PLUS)
    prompts = pairs.checked()
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.execute(
        n, files, prompts + [prompts[i] for i in REPEATS], EXE, READY, b.vector(v)
    )
    verify(ref, files)
    record = {"seconds": sec, "sha": checksum(tmp)}
    tmp.replace(READY.with_suffix(".bin"))
    j.c.save(READY, cfg, record, checked)
    print("Verified full context traces", len(prompts), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield pairs.job()
    yield Work(
        "address-trace-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (p.d.BUILD,),
    )
    yield Work(
        "address-trace",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, word.READY, pairs.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run()
