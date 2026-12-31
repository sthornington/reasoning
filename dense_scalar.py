"""Causal rescue from a single start-marker scalar, without a donor request."""

import subprocess
import sys
from pathlib import Path

import dense_gate_decision as gate
from binding_portable import checksum
from skills_probe import digest
from width_study import read

prior, t, e, c = gate.prior, gate.t, gate.e, gate.c
ROOT = gate.ROOT / "scalar"
EXE, CPP, BUILD = ROOT / "run", ROOT / "run.cpp", ROOT / "build.json"
BASE, RESET = "intact", "restore"
CASES = {
    BASE: (0, ()),
    "row": (1, (0,)),
    "first": (2, (0,)),
    "second": (3, (0,)),
    "erase": (4, ()),
    "live": (5, (0,)),
    "twice": (6, (0,)),
    RESET: (0, ()),
}

TAP = """
struct Scalar {
    int mode=0, length=0;
    float constant=0.0f;
    bool observed=false;
    void begin(int n) {
        require(!length && n>0 && n<=512,"Invalid length");
        length=n;
        observed=false;
    }
    void finish() {
        require(length && observed,"Did not see layer two");
        length=0;
    }
    static bool visit(ggml_tensor *t,bool ask,void *arg) {
        auto &s=*static_cast<Scalar*>(arg);
        bool match=s.length && !std::strcmp(t->name,"ffn_swiglu-2");
        if(ask) return match;
        require(match && !s.observed && t->type==GGML_TYPE_F32 && t->ne[0]==8448 &&
                ggml_nelements(t)==s.length*8448 && ggml_is_contiguous(t),"Wrong activation");
        s.observed=true;
        auto get=[t](size_t i) {
            float f;
            ggml_backend_tensor_get(t,&f,i*sizeof(float),sizeof(float));
            require(std::isfinite(f),"Nonfinite value");
            return f;
        };
        float original=get(0), twin=get(8352);
        bool intact=s.mode==0 || s.mode==4;
        require(original==(intact?twin:0.0f),"Gate or match changed");
        if(s.length==1) {
            require(twin!=0.0f,"No start value");
            if(s.constant==0.0f) s.constant=twin;
            require(s.constant==twin,"Isolated token not reproducible");
        } else if(s.mode>=2) {
            const size_t pos=s.mode==3?8448:0;
            float target=s.mode==4?0.0f:(s.mode==5?twin:(s.mode==6?2:1)*s.constant);
            require(pos==0 || get(pos)==0.0f,"Nonzero second activation");
            ggml_backend_tensor_set(t,&target,pos*sizeof(float),sizeof(float));
            require(get(pos)==target && get(8352)==twin,"Wrong start intervention");
        }
        return true;
    }
};
static Scalar scalar;
"""
INIT = """
    for(int run=0;run<2;++run) {
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        runner.add(0,0,1,true);
        scalar.begin(1);
        runner.decode();
        scalar.finish();
    }
    llama_memory_clear(llama_get_memory(ctx),true);
"""


def source():
    text = gate.source()
    for old, new in [
        ('#include "llama.h"', '#include <cstring>\n#include "llama.h"'),
        ("struct Runner {", TAP + "\nstruct Runner {"),
        ("argc>=3 && argc<=259", "argc>=4 && argc<=5"),
        ("for(int i=3; i<argc; ++i)", "for(int i=4; i<argc; ++i)"),
        (
            "    cp.kv_unified=false;",
            """    cp.kv_unified=false;
    scalar.mode=std::stoi(argv[3]);
    require(scalar.mode>=0 && scalar.mode<=6,"Invalid mode");
    cp.cb_eval=Scalar::visit;
    cp.cb_eval_user_data=&scalar;""",
        ),
        ("    Switch gates;", INIT + "\n    Switch gates;"),
        (
            "            decode();\n            if(i<n) replies[i].push_back(next(-1));",
            """            require(p.size()>1 && p[0]==1,"Different start marker");
            scalar.begin(int(p.size()));
            decode();
            scalar.finish();
            if(i<n) replies[i].push_back(next(-1));""",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Unexpected scalar runner")
        text = text.replace(old, new)
    return text


def spec():
    return {
        "native": e.built(),
        "cpp": digest(source()),
        "runtime": e.runtime(),
        "script": checksum(Path(__file__)),
    }


def built(file=None):
    out = c.load(file or BUILD, spec())
    if CPP.read_text() != source() or out != {"exe": checksum(EXE)}:
        raise ValueError("Changed scalar experiment")
    return out


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    CPP.write_text(source())
    e.m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([EXE], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Unlinked scalar experiment")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(arm, panel):
    if arm not in CASES or panel not in t.PANELS:
        raise ValueError("Invalid intervention")
    return ROOT / panel / (arm + ".json")


def layout(arm, panel):
    marker(arm, panel)
    cfg, files = prior.layout(gate.WIDE, panel)
    cfg.update(
        experiment=spec(),
        build=built(),
        rule=arm,
        original=read(prior.marker(gate.WIDE, panel))["digest"],
        prior_gate=read(gate.marker(gate.RESET, panel))["digest"],
        gate_code=checksum(Path(gate.__file__)),
        mode=CASES[arm][0],
        removed=list(CASES[arm][1]),
    )
    return cfg, files


def checked(arm, panel, file=None):
    cfg, _ = layout(arm, panel)
    doc = c.load(file or marker(arm, panel), cfg)
    ref = None
    if arm in (BASE, RESET, "row"):
        ref = gate.checked("row" if arm == "row" else gate.BASE, panel)[1]
    return cfg, doc, t.validate(cfg, doc, ref)


def run(arm, panel):
    dst = marker(arm, panel)
    if dst.is_file():
        return checked(arm, panel)
    cfg, files = layout(arm, panel)
    dst.parent.mkdir(exist_ok=True, parents=True)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [EXE, *files, str(CASES[arm][0]), *map(str, CASES[arm][1])],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = e.Engine(proc, cfg["switch"])
            data = t.collect(engine, panel)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    data["buffers"] = buffers
    if panel == t.TRANSFER:
        data["catalog"]["buffers"] = buffers
        for run in data["catalog"]["runs"][e.STATIC].values():
            run["data"]["buffers"] = buffers
    c.save(dst, cfg, data, lambda file: checked(arm, panel, file))
    print("Verified complete responses", arm, panel, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "scalar-build",
        BUILD,
        ("python3", "dense_scalar.py", "build"),
        (e.BUILD, gate.BUILD),
    )
    for panel in t.PANELS:
        for arm in CASES:
            needs = [
                BUILD,
                prior.marker(gate.WIDE, panel),
                gate.marker(gate.RESET, panel),
            ]
            if arm != BASE:
                needs.append(marker(BASE, panel))
            if arm == RESET:
                needs.extend(marker(x, panel) for x in CASES if x not in (BASE, RESET))
            if panel == t.TRANSFER:
                needs.append(marker(arm, t.BOUND))
            yield Work(
                f"scalar-{panel}-{arm}",
                marker(arm, panel),
                (*t.d.CMD[:-1], "dense_scalar.py", arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(*sys.argv[1:])
