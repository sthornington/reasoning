"""Select one layer by causal transfer and capture its pre- and post-projection states."""

import math
import sys
from pathlib import Path

import dense_joint_compact as u
import dense_recall_inputs as s
import dense_route_attention_report as r
from binding_portable import checksum
from skills_probe import digest
from width_study import read

j, t, root = s.j, s.t, s.ROOT
base = t.base
SCRIPT = Path(__file__)
BUILD = root / "build.json"
LOCK = root / "site.json"
HEAD = 4096
STEPS = len(s.POSITIONS) + 2
SIZE = s.N * 2 * len(s.ORDER) + s.GUARDS
REPLAY = tuple(range(0, SIZE, 64))


def source(w):
    text = base.trace.source()
    helper = """
    int next=0, layer=-1, length=0;
    std::vector<float> in, out;
    bool inspect(ggml_tensor *t,bool ask) {
        if(ask) return true;
        const int width=next==0 ? 4096 : dim;
        check(t->type==GGML_TYPE_F32 && t->ne[0]==width &&
              ggml_is_contiguous(t) && ggml_nelements(t)==int64_t(length)*width,
              "Unexpected projection dimensions");
        auto &values = next==0 ? in : out;
        const int offsets[]={OFFSETS};
        values.resize((sizeof(offsets)/sizeof(*offsets)+2)*width);
        int slot=0;
        auto read_vector=[&](int i) {
            check(i>=0 && i<length,"Invalid position");
            ggml_backend_tensor_get(t,values.data()+slot++*width,size_t(i)*width*sizeof(float),width*sizeof(float));
        };
        for(int k:offsets) read_vector(length-k);
        read_vector(0);
        read_vector(length/2);
        ++next;
        return true;
    }
""".replace("OFFSETS", ",".join(map(str, s.POSITIONS)))
    for old, new in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {base.DIMS[w]},"),
        (
            "llama_model_n_layer(model) == 26",
            "llama_model_n_layer(model) == 26 && llama_model_n_embd(model)==dim",
        ),
        ("struct Capture {", "struct Capture {" + helper),
        (
            "    int s = tap.site;",
            """    if (tap.next<2 && (std::string(tap.next==0?"kqv_out-":"attn_out-")+std::to_string(tap.layer))==t->name)
        return tap.inspect(t,ask);
    int s = tap.site;""",
        ),
        (
            "    int count;",
            """    check(bool(std::cin >> state.layer) && state.layer>=0 && state.layer<26,"Wrong layer");
    int count;""",
        ),
        (
            "        state.count = 0;",
            "        state.length=n; state.next=0; state.count = 0;",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            """        check(state.next==2,"Missing projection");
        for(const auto *buf:{&state.in,&state.out}) {
            for(auto v:*buf) check(std::isfinite(v),"Nonfinite feature");
            raw.write(reinterpret_cast<const char *>(buf->data()),buf->size()*sizeof(float));
        }""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Changed recorder")
        text = text.replace(old, new)
    return text


def exe(w):
    return root / ("record-" + w)


def marker(w):
    if w not in base.DIMS:
        raise ValueError("Unknown deployment")
    return root / (w + ".json")


def build_config():
    return {
        "source": {w: digest(source(w)) for w in base.DIMS},
        "program": checksum(SCRIPT),
        "parent": base.trace.build_config(),
    }


def built(file=BUILD):
    data = j.c.load(file, build_config())
    for w in base.DIMS:
        if checksum(exe(w)) != data[w] or exe(w).with_suffix(
            ".cpp"
        ).read_text() != source(w):
            raise ValueError("Changed capture binary")
    return data


def build():
    if BUILD.exists():
        return built()
    root.mkdir(parents=True, exist_ok=True)
    data = {}
    for w in base.DIMS:
        cpp = exe(w).with_suffix(".cpp")
        cpp.write_text(source(w))
        base.trace.t.c.trace.v.runner.BUILD.build(cpp, exe(w))
        data[w] = checksum(exe(w))
    j.c.save(BUILD, build_config(), data, built)


def ranking(errors):
    if len(errors) != 2 or any(
        len(seq) != 26 or not all(math.isfinite(v) and v >= 0 for v in seq)
        for seq in errors
    ):
        raise ValueError("Expected 26 comparable single-layer scores at both widths")
    return min(range(26), key=lambda i: sum(row[i] for row in errors))


def selection():
    return {
        "driver": checksum(SCRIPT),
        "metric": checksum(Path(r.__file__)),
        "traces": {w: read(t.stage().marker(w))["digest"] for w in base.DIMS},
    }


def selected(file=LOCK):
    data = j.c.load(file, selection())
    if data["site"] != ranking([data["errors"][w] for w in base.DIMS]):
        raise ValueError("Choice changed")
    return data


def choose():
    if LOCK.exists():
        return selected()
    metrics = {}
    for w in base.DIMS:
        rows, doc = t.stage().checked(w)
        by_label = {k: z for k, z, *_ in r.results(rows, doc["scores"])}
        metrics[w] = [by_label[str(i)] for i in range(26)]
    site = ranking(list(metrics.values()))
    j.c.save(LOCK, selection(), {"site": site, "errors": metrics}, selected)
    print("Frozen layer", site, [z[site] for z in metrics.values()], flush=True)


def stride(w):
    return (base.DIMS[w] + HEAD) * 4 * STEPS + base.trace.REC.size


def config(w):
    return {
        "driver": checksum(SCRIPT),
        "inputs": read(s.READY)["digest"],
        "native": built(),
        "chosen": read(LOCK)["digest"],
        "site": selected()["site"],
        "base": j.c.load(u.DONE, u.config())[u.key(w, u.PACK)],
    }


def validate(path, w):
    n = stride(w)
    if path.stat().st_size != (SIZE + len(REPLAY)) * n:
        raise ValueError("Truncated measurements")
    with path.open("rb") as f:
        for i in range(SIZE):
            f.seek((i + 1) * n - base.trace.REC.size)
            z = base.trace.REC.unpack(f.read(base.trace.REC.size))
            base.trace.t.path.winner(z[4:6] + z[8:])
        for i, h in enumerate(REPLAY, SIZE):
            f.seek(i * n)
            copy = f.read(n)
            f.seek(h * n)
            if f.read(n) != copy:
                raise ValueError("Changed feature replay")
    return checksum(path)


def checked(w, file=None):
    m = marker(w)
    data = j.c.load(file or m, config(w))
    if (
        not 0 < data["seconds"] < 3600
        or validate(m.with_suffix(".bin"), w) != data["hash"]
    ):
        raise ValueError("Changed trace")
    return data


def run(w):
    m = marker(w)
    if m.exists():
        return checked(w)
    cfg = config(w)
    files = u.files(w, u.PACK)
    ids = s.checked()
    s.a.verify(cfg["base"], files)
    tmp, sec = base.native.execute(
        w, files, ids + [ids[i] for i in REPLAY], exe(w), m, head=f"{cfg['site']} "
    )
    sha = validate(tmp, w)
    s.a.verify(cfg["base"], files)
    tmp.replace(m.with_suffix(".bin"))
    j.c.save(m, cfg, {"hash": sha, "seconds": sec}, lambda f: checked(w, f))
    print(
        "Verified projection inputs and outputs",
        w,
        cfg["site"],
        round(sec, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield s.job()
    cpu = ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name)
    yield Work("distill-short-build", BUILD, (*cpu, "build"), (s.READY,))
    yield Work(
        "distill-short-select",
        LOCK,
        (*cpu, "select"),
        tuple(t.stage().marker(w) for w in base.DIMS),
    )
    for w in base.DIMS:
        yield Work(
            "distill-short-trace-" + w,
            marker(w),
            (*j.c.d.job().command[:-2], SCRIPT.name, w),
            (s.READY, BUILD, LOCK, u.DONE),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        arg = sys.argv[1]
        if arg == "build":
            build()
        elif arg == "select":
            choose()
        else:
            run(arg)
