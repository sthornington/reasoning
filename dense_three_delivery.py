"""Compare the same signed activation change at its natural and final sites."""

import math
import struct
import sys
from functools import cache
from pathlib import Path

import dense_three_gate_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

g, t = trial.g, trial.t
b, j, source = g.s.b, g.j, g.s.source
SCRIPT = Path(__file__)
ROOT = g.ROOT / "delivery"
EXE = ROOT / "deliver"
BUILD = ROOT / "native.json"
READY = ROOT / "result.json"
FILES = (g.ORIGINAL, g.RAW, g.FLIP)
SITES = (13, 25)
GAINS = (1, -1, 4, -4, 16, -16, 64, -64)
CELLS = ((0, 0), *((site, gain) for site in SITES for gain in GAINS))
REC = struct.Struct("<4f")
STRIDE = REC.size * len(CELLS)


def code():
    text = source.native.CPP.read_text()
    start = text.index("struct Swap {")
    end = text.index("std::vector<int> prompt(", start)
    text = (
        text[:start]
        + """
struct Swap {
    int file=0, mask=-1, events=0, n=0;
    std::array<int,5> edge{};
    Values pre, early, last, positive, delta;
    float gain=0;
    void tap(ggml_tensor *t, int site) {
        check(events++==site && t->type==GGML_TYPE_F32 && t->ne[0]==dim &&
              ggml_is_contiguous(t) && ggml_nelements(t)==dim*(site==2 ? 1 : edge.back()),
              "Bad decision tap");
        size_t size=dim*(site==0 ? edge.back() : 1);
        size_t offset=sizeof(float)*(ggml_nelements(t)-size);
        Values state(size);
        ggml_backend_tensor_get(t,state.data(),offset,size*sizeof(float));
        for(float value:state) check(std::isfinite(value),"Nonfinite state");
        if (site==0) {
            if(file==0 && mask<0) pre=state;
            else check(pre==state,"Upstream activity changed");
            return;
        }
        if (file==0 && mask<0) {
            (site==1 ? early : last)=state;
            return;
        }
        if(file!=0) {
            if(site==1 && file==1) positive=state;
            if(site==1 && file==2) {
                check(positive.size()==dim,"Missing forward write");
                delta.resize(dim);
                for(int i=0;i<dim;++i) delta[i]=(positive[i]-state[i])*.5f;
            }
            return;
        }
        if (site==1) check(state==early,"Different unedited write");
        if (mask!=site) return;
        if (site==2) check(state==last,"Different unedited final residual");
        check(delta.size()==dim,"No direction");
        for(int i=0;i<dim;++i) state[i]+=gain*delta[i];
        ggml_backend_tensor_set(t,state.data(),offset,dim*sizeof(float));
    }
};

bool capture(ggml_tensor *t, bool ask, void *data) {
    int site=!std::strcmp(t->name,"ffn_inp-13") ? 0 :
             !std::strcmp(t->name,"l_out-13") ? 1 :
             !std::strcmp(t->name,"l_out-25") ? 2 : -1;
    if(ask) return site>=0;
    check(site>=0,"Unexpected callback");
    static_cast<Swap *>(data)->tap(t,site);
    return true;
}

"""
        + text[end:]
    )
    for old, new in (
        ("argc == 6", "argc == 7"),
        ("threads, second adapter", "threads, second and third adapters"),
        (
            "llama_adapter_lora_init(model, argv[5])};",
            "llama_adapter_lora_init(model, argv[5]), llama_adapter_lora_init(model, argv[6])};",
        ),
        ("adapters[0] && adapters[1],", "adapters[0] && adapters[1] && adapters[2],"),
        ("state.events == 2", "state.events == 3"),
    ):
        if text.count(old) != 1:
            raise ValueError("Changed native harness")
        text = text.replace(old, new)
    start = text.index("        auto right = run(1, -1);")
    end = text.index("        check(run(0, -1)", start)
    return (
        text[:start].replace(
            "Exact factorial exchanges at layer 22 on one GPU, with the two real adapters.",
            "Inject the signed change from two adapters into a third.",
        )
        + """
        auto save=[&](const Values &y) {
            auto top=std::max_element(y.begin(),y.end());
            Score scores{y[a],y[b],float(top-y.begin()),*top};
            out.write(reinterpret_cast<const char*>(scores.data()),sizeof(scores));
        };
        save(left);
        state.positive.clear();
        state.delta.clear();
        run(1,-1);
        run(2,-1);
        for (int site:{1,2}) {
            state.gain=0;
            check(run(0,site)==left,"Zero effect failed");
            for (int scale:{1,-1,4,-4,16,-16,64,-64}) {
                state.gain=float(scale);
                save(run(0,site));
            }
        }
"""
        + text[end:]
    )


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "code": digest(code()),
        "parent": source.native.checked(),
    }


def built(file=BUILD):
    saved = j.c.load(file, build_config())
    if EXE.with_suffix(".cpp").read_text() != code() or checksum(EXE) != saved:
        raise ValueError("Changed native transport")
    return saved


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = EXE.with_suffix(".cpp")
    path.write_text(code())
    source.f.d.h.stage().z.RUNNER.build(path, EXE)
    j.c.save(BUILD, build_config(), checksum(EXE), built)


@cache
def inputs():
    rows = []
    for label, requests in t.r.inputs().items():
        qs = g.s.opening.draw(label)
        for q, ids in zip(qs, requests, strict=True):
            gold = b.LABELS[q.answer]
            (other,) = [b.LABELS[v] for v in t.r.tr.s.CODES[q.code] if v != q.answer]
            rows.append(source.row((gold, other), ids))
    if len(rows) != 768 or len({tuple(r[3:]) for r in rows}) != 768:
        raise ValueError("Missing independent prefix")
    return rows


def config():
    return {
        "driver": checksum(SCRIPT),
        "program": built(),
        "prefixes": digest(inputs()),
        "weights": read(g.READY)["digest"],
        "replay": read(trial.stage().marker(t.DIRECT, g.RESET))["digest"],
        "deployments": [g.deployment(k)[1] for k in FILES],
    }


def parse(blob, seq):
    dup = source.repeats(len(seq))
    if len(blob) != STRIDE * (len(seq) + len(dup)):
        raise ValueError("Changed delivery length")
    for i, k in enumerate(dup, len(seq)):
        if blob[i * STRIDE : (i + 1) * STRIDE] != blob[k * STRIDE : (k + 1) * STRIDE]:
            raise ValueError("Repeated prefix changed")
    out = []
    for i, v in enumerate(seq):
        cells = []
        for a, z, token, top in REC.iter_unpack(blob[i * STRIDE : (i + 1) * STRIDE]):
            if not (
                all(map(math.isfinite, (a, z, top)))
                and token.is_integer()
                and 0 <= token < 131072
                and max(a, z) <= top
            ) or (token in v[:2] and (a, z)[v.index(token)] != top):
                raise ValueError("Unexpected delivery logits")
            cells.append((a - z, int(token)))
        out.append(cells)
    return out


def checked(file=READY):
    doc = j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Replay changed")
    return parse(raw.read_bytes(), inputs())


def run():
    if READY.exists():
        return checked()
    cfg = config()
    models = [g.deployment(k) for k in FILES]
    size, _, paths = models[0]
    if (
        len({v[2][0] for v in models}) != 1
        or len({v[1]["adapter"] for v in models}) != 3
    ):
        raise ValueError("Unmatched controls")

    def verify():
        for _, ref, files in models:
            g.tr.r.t.a.verify(ref, files)

    verify()
    seq = inputs()
    tmp, sec = source.f.v.c.base.native.execute(
        size,
        paths,
        seq + [seq[i] for i in source.repeats(len(seq))],
        EXE,
        READY,
        extra=tuple(z[2][1] for z in models[1:]),
    )
    verify()
    doc = {"seconds": sec, "sha": checksum(tmp)}
    tmp.replace(READY.with_suffix(".bin"))
    j.c.save(READY, cfg, doc, checked)
    print("Verified signed delivery", len(seq), round(sec, 1), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "three-delivery-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (source.native.BUILD,),
    )
    yield Work(
        "three-delivery-compare",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, g.READY, trial.stage().marker(t.DIRECT, g.RESET)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run()
