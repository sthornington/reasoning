"""Capture the final feed-forward state and stop margin for self-distillation."""

import sys
from functools import cache
from pathlib import Path

import dense_three_depth_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

b, c, j = t.b, t.c, t.j
SCRIPT = Path(__file__)
ROOT = t.ROOT / "finish"
BUILD = ROOT / "native.json"
MODELS = (t.ORIGINAL, "keep4", "keep7")
TOTAL, GUARDS, FEATURES = 2016, 1440, 8448
REPEATS = tuple(range(0, TOTAL, 48))


def program(n):
    text = b.CPP.read_text() if n == 0 else t.program(n)

    def modify(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Unexpected decoder")
        text = text.replace(old, new)

    modify("rows<=1440", "rows<=2200")
    modify(
        "    int stage=0;",
        "    std::array<float,8448> feature{};\n    float rms=0;\n    int stage=0;",
    )
    modify(
        "    if(ask) return read || write;",
        f"""
    const bool feature=!std::strcmp(t->name,"ffn_swiglu-{25 - n}");
    if(ask) return read || feature || write;""",
    )
    modify(
        "    check((read || write) && b.stage++==(read ? 0 : 1) &&",
        """
    if(feature) {
        check(b.stage++==1 && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
              t->ne[0]==8448 && ggml_nelements(t)==8448, "Invalid final features");
        ggml_backend_tensor_get(t,b.feature.data(),0,sizeof(b.feature));
        return true;
    }
    check((read || write) && b.stage++==(read ? 0 : 2) &&""",
    )
    modify(
        "        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));",
        """
        double sq=0; for(float v:r) sq+=double(v)*v;
        b.rms=float(std::sqrt(sq/width+1e-5));
        ggml_backend_tensor_set(t,r.data(),0,sizeof(r));""",
    )
    start = text.index("        std::vector<llama_token> reply;")
    stop = text.index("        if (j == 0", start)
    return (
        text[:start]
        + """
        bridge.stage=0;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 && bridge.stage==3,"Incomplete trace");
        const float *p=llama_get_logits_ith(ctx,-1);
        check(p && bridge.rms>0,"Missing final logits");
        float other=-INFINITY;
        for(int k=0;k<vocab;++k) {
            check(std::isfinite(p[k]),"Bad logit");
            if(k!=2) other=std::max(other,p[k]);
        }
        float data[]={bridge.rms,p[2],other};
        raw.write(reinterpret_cast<const char*>(bridge.feature.data()),sizeof(bridge.feature));
        raw.write(reinterpret_cast<const char*>(data),sizeof(data));
        check(bool(raw),"Write failed");
"""
        + text[stop:]
    )


def binary(n):
    return ROOT / ("finish" + str(n))


def spec():
    return {
        "driver": checksum(SCRIPT),
        "ref": t.built(),
        "source": [digest(program(n)) for n in (0, *t.f.COUNTS)],
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for n in (0, *t.f.COUNTS):
        exe = binary(n)
        if (
            exe.with_suffix(".cpp").read_text() != program(n)
            or checksum(exe) != doc[str(n)]
        ):
            raise ValueError("Different inference binary")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = spec()
    doc = {}
    for n in (0, *t.f.COUNTS):
        exe = binary(n)
        cpp = exe.with_suffix(".cpp")
        cpp.write_text(program(n))
        b.d.source.f.d.h.stage().z.RUNNER.build(cpp, exe)
        doc[str(n)] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


@cache
def inputs():
    inputs = c.tr.inputs()
    seq = [row for k in (*c.tr.PANEL, "guards") for row in inputs[k]]
    train = b.g.s.cases(b.g.s.TRAIN)
    if len(seq) != GUARDS:
        raise ValueError("Missing protected prefixes")
    for i, case in enumerate(train):
        prefix = case[3:-1]
        if prefix[:-1] != seq[i // 2] or prefix[-1] not in b.g.s.b.LABELS.values():
            raise ValueError("Bad termination context")
        seq.append(prefix)
    if (
        len(seq) != TOTAL
        or len(set(map(tuple, seq))) != TOTAL
        or any(len(v) >= 488 for v in seq)
    ):
        raise ValueError("Bad capture panel")
    return seq


def marker(key):
    if key not in MODELS:
        raise ValueError("Unknown depth")
    return ROOT / (key + ".json")


def config(key):
    return {
        "driver": checksum(SCRIPT),
        "binary": built(),
        "file": t.deployment(key)[1],
        "prefixes": digest(inputs()),
        "direction": b.checked_files()["vectors"][b.MAIN],
        "restore": read(t.marker(t.RESET))["digest"],
    }


def checked(key, file=None):
    dest = marker(key)
    doc = j.c.load(file or dest, config(key))
    raw = dest.with_suffix(".bin")
    size = (FEATURES + 3) * 4
    if (
        raw.stat().st_size != size * (TOTAL + len(REPEATS)) + b.STATS.size
        or checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 1200
    ):
        raise ValueError("Changed activations")
    with raw.open("rb") as stream:
        for jx, ix in enumerate(REPEATS):
            stream.seek(ix * size)
            a = stream.read(size)
            stream.seek((TOTAL + jx) * size)
            if stream.read(size) != a:
                raise ValueError("Unstable replay")
    return raw


def run(key):
    dest = marker(key)
    if dest.exists():
        return checked(key)
    cfg = config(key)
    n, ref, files, v = t.deployment(key)
    if v != b.MAIN:
        raise ValueError("Changed connection")
    verify = c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    raw, sec = t.execute(
        n, files, seq + [seq[i] for i in REPEATS], binary(n), dest, b.vector(v)
    )
    verify(ref, files)
    result = {"sha": checksum(raw), "seconds": sec}
    raw.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, result, lambda p: checked(key, p))
    print(
        "Verified final feed-forward states", key, len(seq), round(sec, 1), flush=True
    )


def jobs():
    from campaign import Work

    yield Work(
        "finish-trace-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (t.BUILD,),
    )
    for key in MODELS:
        yield Work(
            "finish-trace-" + key,
            marker(key),
            (*j.c.d.job().command[:-2], SCRIPT.name, key),
            (BUILD, t.marker(t.RESET), c.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
