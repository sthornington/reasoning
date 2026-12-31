"""Gather the narrow layer 22 features and a matched wide training target."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_tail as t
from binding_portable import checksum
from skills_probe import digest

j, c, d, z = t.j, t.c, t.d, t.z
f, r, s = d.f, d.r, d.r.s
ROOT = d.ROOT / "bridge"
SCRIPT = Path(__file__)
BUILD = ROOT / "native.json"
K = 22
FIT, PARENT, BACK = "fit", "padded", "reset"
ORDER = (FIT, PARENT, BACK)
N = 480
DUP = tuple(range(0, N, 40))
HISTORY = tuple(i for i in range(f.HISTORY) if i % 8 < 4)


def pairings():
    qs = s.study()[s.TRAIN]
    p = f.pairs.partners(qs)
    lut = {idx: len(p) + k for k, idx in enumerate(HISTORY)}
    p.extend(lut[i ^ 2] for i in HISTORY)
    if len(p) != N or any(i == v or p[v] != i for i, v in enumerate(p)):
        raise ValueError("Unmatched donor")
    return p


@cache
def examples():
    h = f.steps.d.checked()
    first = r.origin.inputs()[s.TRAIN]
    seq = first + [h[i][0] for i in HISTORY]
    held = t.requests()
    if (
        len(seq) != N
        or len(first) != r.N
        or len(set(map(tuple, seq))) != N
        or set(map(tuple, held)) & set(map(tuple, seq))
    ):
        raise ValueError("Invalid training split")
    return seq + [seq[k] for k in DUP]


def marker(m):
    if m not in ORDER:
        raise ValueError("Unknown run")
    return ROOT / (m + ".json")


def width(m):
    marker(m)
    return d.HIDDEN if m == PARENT else d.WIDTHS[K]


def exe(m):
    return ROOT / ("capture-" + str(width(m)))


def code(m):
    text = c.trace.source()
    for a, b in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {f.W},"),
        (
            "struct Capture {",
            f"""constexpr int hidden = {width(m)};
struct Capture {{
    int n=0; bool seen=false; std::vector<float> sample=std::vector<float>(4*hidden);
""",
        ),
        (
            '    if (ask) return match || !std::strcmp(t->name, "result_norm");',
            """    bool ff=!std::strcmp(t->name,"ffn_swiglu-22");
    if (ask) return match || ff || !std::strcmp(t->name,"result_norm");
    if (ff) {
        check(!tap.seen && s==45 && t->type==GGML_TYPE_F32 && t->ne[0]==hidden &&
              ggml_nelements(t)==tap.n*hidden && ggml_is_contiguous(t),"Wrong down input");
        int j=0;
        for(int i:{0,tap.n/2,tap.n-2,tap.n-1}) {
            float *out=tap.sample.data()+j++*hidden;
            ggml_backend_tensor_get(t,out,i*hidden*sizeof(float),hidden*sizeof(float));
            for(int k=0;k<hidden;++k) check(std::isfinite(out[k]),"Invalid state");
        }
        tap.seen=true;
        return true;
    }""",
        ),
        (
            "        state.count = 0;",
            "        state.n=n;state.seen=false;state.count = 0;",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            """        check(state.seen,"No hidden state");
        raw.write(reinterpret_cast<const char *>(state.sample.data()),4*hidden*sizeof(float));
        raw.write(reinterpret_cast<const char *>(state.last[45].data()),dim*sizeof(float));""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
    ]:
        if text.count(a) != 1:
            raise ValueError("Unexpected hook")
        text = text.replace(a, b)
    return text


def build_config():
    return {
        "script": checksum(SCRIPT),
        "sources": [digest(code(m)) for m in (FIT, PARENT)],
        "parent": c.trace.built(),
    }


def built(file=BUILD):
    doc = j.c.load(file, build_config())
    if doc != {m: checksum(exe(m)) for m in (FIT, PARENT)}:
        raise ValueError("Modified capture")
    return doc


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in (FIT, PARENT):
        cpp = exe(m).with_suffix(".cpp")
        cpp.write_text(code(m))
        z.RUNNER.build(cpp, exe(m))
    j.c.save(BUILD, build_config(), {m: checksum(exe(m)) for m in (FIT, PARENT)}, built)


def deployment(m):
    return d.original(PARENT) if m == PARENT else d.deployment(FIT)


def config(m):
    return {
        "script": checksum(SCRIPT),
        "source": built(),
        "ref": deployment(m)[1],
        "sample": digest(examples()),
        "pairs": digest(pairings()),
        "run": m,
    }


def stride(m):
    return (4 * width(m) + f.W) * 4 + c.trace.REC.size


def validate(m, file):
    block = stride(m)
    if file.stat().st_size != (N + len(DUP)) * block:
        raise ValueError("Incomplete capture")
    with file.open("rb") as h:
        for i in range(N):
            h.seek((i + 1) * block - c.trace.REC.size)
            c.trace.winner(c.trace.REC.unpack(h.read(c.trace.REC.size)))
        for k, i in enumerate(DUP, N):
            h.seek(i * block)
            orig = h.read(block)
            h.seek(k * block)
            if h.read(block) != orig:
                raise ValueError("Nonrepeatable intervention")
        if m == PARENT:
            size = f.W * 4
            for src, indices, offset in [
                (r, range(r.N), 0),
                (f.steps.capture(), HISTORY, r.N),
            ]:
                src.checked(c.BASE, verify=True)
                with src.marker(c.BASE).with_suffix(".bin").open("rb") as prev:
                    for k, i in enumerate(indices, offset):
                        prev.seek(i * c.trace.stride(c.W) + 45 * size)
                        h.seek(k * block + 4 * width(m) * 4)
                        if h.read(size) != prev.read(size):
                            raise ValueError("Different donor at layer 22")


def checked(m, file=None, verify=False):
    marker(m)
    data = j.c.load(file or marker(m), config(m))
    raw = marker(m).with_suffix(".bin")
    if verify:
        validate(m, raw)
        if checksum(raw) != data["sha"]:
            raise ValueError("Modified capture")
    if (
        not 0 < data["seconds"] < 900
        or m == BACK
        and data["sha"] != checked(FIT)["sha"]
    ):
        raise ValueError("Invalid run or changed rollback")
    return data


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m, verify=True)
    cfg = config(m)
    w, ref, paths = deployment(m)
    r.t.a.verify(ref, paths)
    tmp, sec = c.base.native.execute(w, paths, examples(), exe(m), dest)
    validate(m, tmp)
    r.t.a.verify(ref, paths)
    data = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, data, lambda file: checked(m, file, True))
    print("Verified bridge inputs", m, N, sec, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "bridge-probe",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (c.trace.BUILD,),
    )
    deps = [BUILD, t.marker(FIT), r.marker(c.BASE), f.steps.capture().marker(c.BASE)]
    for m in ORDER:
        yield Work(
            "bridge-inputs-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(marker(m))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            run(sys.argv[1])
