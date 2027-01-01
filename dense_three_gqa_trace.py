"""Record grouped attention output before projection on development contexts."""

import sys
from functools import cache
from pathlib import Path

import dense_three_address_trace as base
import dense_three_finish_trace as finish
import dense_three_presence_trace as presence
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, t, j, word = base.b, base.t, base.j, base.word
SCRIPT = Path(__file__)
ROOT = presence.ROOT.parent / "attention"
EXE = ROOT / "groups"
BUILD, READY = ROOT / "native.json", ROOT / "contexts.json"
DEPTH, WIDTH = 19, 4096
REASON, STOP, EVIDENCE = 1056, 576, 240
N = REASON + STOP + EVIDENCE
REPEATS = (0, 22, 287, 671, 934, 1055, 1056, 1300, 1631, 1632, 1755, N - 1)


@cache
def inputs():
    seq = finish.inputs()
    xs = seq[:REASON] + seq[finish.GUARDS :] + presence.training()
    if (
        len(seq[finish.GUARDS :]) != STOP
        or len(xs) != N
        or len(set(map(tuple, xs))) != len(xs)
        or set(map(tuple, xs)) & set(map(tuple, presence.prev.inputs()))
        or max(map(len, xs)) >= 488
    ):
        raise ValueError("Expected separate development contexts")
    return xs


def program():
    text = base.p.d.program(7)

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed upstream decoder")
        text = text.replace(old, new)

    change(
        "    int stage=0;",
        """
    int stage=0, depth=0, length=0;
    std::ofstream *trace=nullptr;""",
    )
    sites = ",".join(f'"kqv_out-{k}"' for k in range(DEPTH))
    change(
        "    if(ask) return read || feature || write;",
        """
    static constexpr const char *names[]={"""
        + sites
        + """};
    for(int i=0;i<19;i++) if(!std::strcmp(t->name,names[i])) {
        if(ask) return true;
        auto &state=*static_cast<Bridge*>(data);
        constexpr int size=4096;
        check(state.depth++==i && t->ne[0]==size &&
              ggml_nelements(t)==size*state.length &&
              t->type==GGML_TYPE_F32 && ggml_is_contiguous(t),"Unexpected GQA shape");
        std::array<float,size> data_out;
        ggml_backend_tensor_get(t, data_out.data(), (state.length-1)*sizeof(data_out),sizeof(data_out));
        for(float v:data_out) check(std::isfinite(v),"Invalid attention output");
        state.trace->write(reinterpret_cast<const char*>(data_out.data()),sizeof(data_out));
        return true;
    }
    if(ask) return read || feature || write;""",
    )
    change(
        "        bridge.stage=0;",
        "        bridge.trace=&raw; bridge.depth=0; bridge.length=n; bridge.stage=0;",
    )
    change("bridge.stage==3", "bridge.stage==3 && bridge.depth==19")
    start = text.index("        float data[]={bridge.rms")
    end = text.index("        check(bool(raw)", start)
    return text[:start] + text[end:]


def spec():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(program()),
        "base": base.p.d.built(),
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
        "panel": read(presence.READY)["digest"],
        "input": digest(inputs()),
    }


def checked(file=READY):
    doc = j.c.load(file, config())
    path = READY.with_suffix(".bin")
    size = DEPTH * WIDTH * 4
    if (
        checksum(path) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
        or path.stat().st_size != size * (N + len(REPEATS)) + b.STATS.size
    ):
        raise ValueError("Changed attention states")
    with path.open("rb") as h:
        for k, i in enumerate(REPEATS, N):
            h.seek(k * size)
            repeat = h.read(size)
            h.seek(i * size)
            if h.read(size) != repeat:
                raise ValueError("Repeated attention states changed")
    return path


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, v = word.deployment(word.PLUS)
    seq = inputs()
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    tmp, sec = t.execute(
        n, files, seq + [seq[i] for i in REPEATS], EXE, READY, b.vector(v)
    )
    verify(ref, files)
    record = {"seconds": sec, "sha": checksum(tmp)}
    tmp.replace(READY.with_suffix(".bin"))
    j.c.save(READY, cfg, record, checked)
    print("Verified pre-projection traces", len(seq), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "group-trace-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (base.p.d.BUILD,),
    )
    yield Work(
        "group-trace",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "capture"),
        (BUILD, word.READY, presence.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run()
