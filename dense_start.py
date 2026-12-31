"""A portable first-position residual for a native compact GGUF deployment."""

import math
import struct
import subprocess
import sys
from pathlib import Path

import dense_budget_trial as trial
from binding_portable import checksum
from skills_probe import digest
from width_study import read

e, t, c = trial.e, trial.t, trial.c
ROOT = trial.pack.ROOT / "start"
EXE, CPP, BUILD = ROOT / "run", ROOT / "run.cpp", ROOT / "build.json"
WIDE = trial.pack.WIDE
SMALL = trial.pack.KEYS[:3]
PLAIN, OWN, DONOR, LAYER, RESTORE = ARMS = (
    "plain",
    "own",
    "donor",
    "layer2",
    "restore",
)
BYTES = 25 * 3072 * 4
TAP = """
struct Start {
    using Row=std::array<float,3072>;
    std::array<Row,25> states;
    int mode=0, step=0, length=0;
    bool enabled=false;
    void begin(int n) {
        require(n>0 && n<=512 && !enabled,"Wrong prefill");
        length=n;
        step=0;
        enabled=true;
    }
    void finish() {
        require(enabled && step==25,"Missing first position");
        enabled=false;
    }
    static bool visit(ggml_tensor *t,bool ask,void *arg) {
        auto &s=*static_cast<Start*>(arg);
        bool match=s.enabled && s.step<25 &&
                   t->name=="l_out-"+std::to_string(s.step);
        if(ask) return match;
        require(match && t->type==GGML_TYPE_F32 && t->ne[0]==3072 &&
                ggml_nelements(t)==s.length*3072 && ggml_is_contiguous(t),"Bad start tensor");
        auto &row=s.states[s.step];
        if(s.mode==-1) {
            ggml_backend_tensor_get(t,row.data(),0,sizeof(row));
            for(float x:row) require(std::isfinite(x),"Nonfinite start");
        } else if(s.mode==1 || (s.mode==2 && s.step==2)) {
            Row got;
            ggml_backend_tensor_set(t,row.data(),0,sizeof(row));
            ggml_backend_tensor_get(t,got.data(),0,sizeof(got));
            require(!std::memcmp(got.data(),row.data(),sizeof(row)),"Failed write");
        }
        ++s.step;
        return true;
    }
};
static Start start;
"""
INIT = """
    if(start.mode==-1) {
        for(int j=0;j<2;++j) {
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_batch_ext_clear(batch);
            runner.add(0,0,1,true);
            start.begin(1);
            runner.decode();
            start.finish();
            if(j==0) {
                std::ofstream output(argv[4],std::ios::binary|std::ios::trunc);
                output.write(reinterpret_cast<const char*>(start.states.data()),sizeof(start.states));
                output.close();
                require(bool(output),"Start save failed");
            }
            decltype(start.states) restored;
            std::ifstream input_file(argv[4],std::ios::binary);
            input_file.read(reinterpret_cast<char*>(restored.data()),sizeof(restored));
            require(input_file.good() && input_file.peek()==EOF &&
                    !std::memcmp(start.states.data(),restored.data(),sizeof(restored)),
                    "Start replay mismatch");
        }
    } else if(start.mode) {
        std::ifstream input_file(argv[4],std::ios::binary);
        input_file.read(reinterpret_cast<char*>(start.states.data()),sizeof(start.states));
        require(input_file.good() && input_file.peek()==EOF,"Start load failed");
    }
"""


def source():
    text = e.CPP.read_text()

    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed native generation")
        text = text.replace(old, new)

    replace(
        '#include "llama.h"',
        '#include <fstream>\n#include <cstring>\n#include "llama.h"',
    )
    replace("struct Runner {", TAP + "\nstruct Runner {")
    replace(
        'require(argc==3,"Expected model and adapter");',
        """require(argc==5,"Missing start configuration");
    start.mode=std::stoi(argv[3]);
    require(start.mode>=-1 && start.mode<=2 && sizeof(start.states)==307200,"Wrong start mode");""",
    )
    replace(
        "    cp.kv_unified=false;",
        """    cp.kv_unified=false;
    cp.cb_eval=Start::visit;
    cp.cb_eval_user_data=&start;""",
    )
    replace("    Switch gates;", INIT + "\n    Switch gates;")
    replace(
        "            decode();\n            if(i<n) replies[i].push_back(next(-1));",
        """            require(p[0]==1,"Different first token");
            start.begin(int(p.size()));
            decode();
            start.finish();
            if(i<n) replies[i].push_back(next(-1));""",
    )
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
        raise ValueError("Changed start probe")
    return out


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    CPP.write_text(source())
    e.m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([EXE], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Unlinked start probe")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(k, arm):
    if arm == "save" and k in (WIDE, *SMALL):
        return ROOT / k / "state.json"
    if arm not in ARMS or k not in SMALL:
        raise ValueError("Wrong deployment")
    return ROOT / k / (arm + ".json")


def state(k):
    return marker(k, "save").with_suffix(".bin")


def mode(k, arm):
    if arm == "save":
        return -1, k
    if arm in (PLAIN, RESTORE):
        return 0, None
    if arm in (DONOR, OWN, LAYER):
        return (2 if arm == LAYER else 1), (k if arm == OWN else WIDE)
    raise ValueError("Unknown mode")


def config(k, arm):
    marker(k, arm)
    record, files = trial.pack.verify(k)
    choice, which = mode(k, arm)
    cfg = {
        "source": spec(),
        "binary": built(),
        "layout": k,
        "arm": arm,
        "mode": choice,
        "model": record["model"],
        "adapter": record["adapter"],
        "parameters": record["parameters"],
        "bytes": record["bytes"],
        "extra": BYTES if choice > 0 else 0,
    }
    if arm != "save":
        cfg.update(
            original=read(trial.marker(k, t.BOUND))["digest"],
            questions=read(t.b.cases.READY)["digest"],
            parser=checksum(Path(t.b.cases.__file__)),
            runner=checksum(Path(t.__file__)),
        )
    if choice > 0:
        cfg["stored"] = checked(which, "save")[1]["sha"]
    return cfg, files


def check_state(path):
    if path.stat().st_size != BYTES:
        raise ValueError("State size changed")
    raw = path.read_bytes()
    for start in range(0, BYTES, 3072 * 4):
        row = struct.unpack_from("<3072f", raw, start)
        if not all(math.isfinite(x) for x in row) or not any(row):
            raise ValueError("Damaged row")
    return checksum(path)


def checked(k, arm, file=None):
    cfg, _ = config(k, arm)
    doc = c.load(file or marker(k, arm), cfg)
    if arm == "save":
        if doc != {"sha": check_state(state(k))}:
            raise ValueError("Changed start coordinates")
        return cfg, doc, None
    original = checked(k, PLAIN)[1] if arm == RESTORE else None
    scores = t.validate({"rule": arm, "test": t.BOUND}, doc, original)["boundary"]
    return cfg, doc, scores


def run(k, arm):
    dest = marker(k, arm)
    if dest.is_file():
        return checked(k, arm)
    cfg, files = config(k, arm)
    dest.parent.mkdir(exist_ok=True, parents=True)
    option, which = mode(k, arm)
    src = state(which) if which else "-"
    if arm == "save":
        src = dest.with_suffix(".writing")
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [EXE, *files, str(option), src],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            model = e.Engine(proc, "0\n")
            if arm != "save":
                doc = t.collect(model, t.BOUND)
            model.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Bad shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Changed placement")
    if arm == "save":
        doc = {"sha": check_state(src)}
        src.replace(state(k))
    else:
        doc["buffers"] = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    c.save(dest, cfg, doc, lambda file: checked(k, arm, file))
    print("Verified", k, arm, flush=True)


def jobs():
    from campaign import Work

    yield Work("start-build", BUILD, ("python3", "dense_start.py", "build"), (e.BUILD,))
    for arm in ("save", *ARMS):
        for k in (WIDE, *SMALL) if arm == "save" else SMALL:
            needs = [BUILD, trial.pack.DONE, trial.marker(k, t.BOUND)]
            if arm != "save":
                needs.extend((marker(WIDE, "save"), marker(k, "save")))
                if arm != PLAIN:
                    needs.append(marker(k, PLAIN))
                if arm == RESTORE:
                    needs.extend(marker(k, a) for a in (OWN, DONOR, LAYER))
            yield Work(
                "start-" + k + "-" + arm,
                marker(k, arm),
                (*t.d.CMD[:-1], "dense_start.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(*sys.argv[1:])
