"""Capture the four-channel premise input and signed readout on calibration only."""

import sys
from functools import cache
from pathlib import Path

import dense_three_offset_data as data
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

logic, t, ROOT = data.logic, data.t, data.ROOT
SCRIPT = Path(__file__)
BUILD, EXE, READY = ROOT / "native.json", ROOT / "observe", ROOT / "states.json"
W = 2816
STRIDE = (W + 12) * 4
N = data.panel.N
REPEATS = t.b.d.source.repeats(N)


def program():
    code = logic.compact.x.program(t.MAIN)

    def change(a, b):
        nonlocal code
        if code.count(a) != 1:
            raise ValueError("Incorrect capture site")
        code = code.replace(a, b)

    change(
        "    int stage=0;",
        """
    std::array<float,width> norm{};
    std::array<float,12> coordinates{};
    int stage=0, point=0;""",
    )
    change(
        "    if(ask) return read || write || address || query;",
        """
    const int part=!std::strcmp(t->name,"ffn_norm-13") ? 1 :
                   !std::strcmp(t->name,"ffn_up-13") ? 2 :
                   !std::strcmp(t->name,"ffn_gate-13") ? 3 : 0;
    if(ask) return part || read || write || address || query;
    if(part || read) {
        const int site=part ? part : 4;
        const int size=site==1 ? width : hidden;
        check(t->type==GGML_TYPE_F32 && t->ne[0]==size &&
            ggml_nelements(t)>=size && ggml_is_contiguous(t) &&
            !(head.point & (1<<site)),"Invalid layer 13 probe");
        head.point |= 1<<site;
        std::array<float,hidden> a;
        ggml_backend_tensor_get(t,a.data(),sizeof(float)*(ggml_nelements(t)-size),size*sizeof(float));
        for(int i=0;i<size;++i) check(std::isfinite(a[i]),"Nonfinite state");
        if(site==1) std::copy_n(a.data(),width,head.norm.data());
        else for(int j=0;j<4;++j) head.coordinates[(site-2)*4+j]=a[head.channel[j]];
        if(part) return true;
    }""",
    )
    a = code.index("        std::vector<llama_token> reply;")
    b = code.index("        check(bool(raw)", a)
    return (
        code[:a]
        + """
        bridge.stage=0; bridge.slot=-2; bridge.point=0;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 &&
              bridge.stage==2 && bridge.point==30,"Missing captured positions");
        raw.write(reinterpret_cast<const char*>(bridge.norm.data()),sizeof(bridge.norm));
        raw.write(reinterpret_cast<const char*>(bridge.coordinates.data()),sizeof(bridge.coordinates));
"""
        + code[b:]
    )


@cache
def instrument():
    z = isolated(logic.native)
    z.ROOT, z.BUILD, z.EXE, z.SCRIPT = ROOT, BUILD, EXE, SCRIPT
    z.program = program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def config():
    return {
        "driver": checksum(SCRIPT),
        "panel": read(data.READY)["digest"],
        "model": logic.compact.config(logic.MODEL, logic.compact.TRANSFER),
        "native": instrument().built(),
        "split": data.TRAIN,
        "data_source": checksum(data.SCRIPT),
    }


def checked(file=READY):
    doc = t.j.c.load(file, config())
    path = READY.with_suffix(".bin")
    if (
        path.stat().st_size != STRIDE * (N + len(REPEATS)) + t.b.STATS.size
        or not 0 < doc["seconds"] < 7200
        or checksum(path) != doc["sha"]
    ):
        raise ValueError("Unexpected layer capture")
    with path.open("rb") as f:

        def sample(i):
            f.seek(i * STRIDE)
            return f.read(STRIDE)

        if any(sample(i) != sample(k) for k, i in enumerate(REPEATS, N)):
            raise ValueError("Activation repeats changed")
    return path


def run():
    if READY.exists():
        return checked()
    cfg = config()
    seq = data.checked()[data.TRAIN]
    n, ref, files, _ = logic.compact.deployment()
    head = logic.fit.path(logic.MODEL)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["model"]["head"]:
            raise ValueError("Wrong deployment")

    verify()
    tmp, sec = t.t.execute(n, files, seq + [seq[i] for i in REPEATS], EXE, READY, head)
    verify()
    tmp.replace(READY.with_suffix(".bin"))
    t.j.c.save(
        READY,
        cfg,
        {"sha": checksum(READY.with_suffix(".bin")), "seconds": sec},
        checked,
    )
    print(
        "Verified calibration inputs at block 13", len(seq), round(sec, 2), flush=True
    )


def jobs():
    from campaign import Work

    yield data.job()
    yield Work(
        "reason-offset-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (logic.compact.x.BUILD,),
    )
    yield Work(
        "reason-offset-states",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (data.READY, BUILD, logic.marker(logic.BASE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            instrument().build()
        else:
            run()
