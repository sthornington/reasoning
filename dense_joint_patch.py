"""Exchange the layer 2 residual at the first token or at all remaining positions."""

from pathlib import Path

import dense_context_trial as trace
import dense_joint_sort as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = e.c
SCRIPT = Path(__file__)
ROOT = e.ROOT / "patch"
BUILT = ROOT / "build.json"
FIRST, LATER, ALL, SELF, BACK = "first", "later", "all", "self", "back"
FILES = (e.EARLY, e.HOLD, e.START, e.BODY, *e.SORT, e.RESTORE)
ORDER = (e.EARLY, e.HOLD, FIRST, LATER, ALL, SELF, BACK, *FILES[2:])
MEMBERS = """
    int condition=-1, length=0;
    std::vector<float> pre, early, hold;
"""
CHECK = """
        if ((s==4 || s==5) && tap.condition<=8) {
            size_t full = size_t(dim)*size_t(tap.length);
            check(ggml_nelements(t)==int64_t(full),"Missing token");
            std::vector<float> values(full);
            ggml_backend_tensor_get(t,values.data(),0,full*sizeof(float));
            if(s==4) {
                if(tap.condition==0) tap.pre=values;
                else check(values==tap.pre,"Intervention changed an earlier layer");
            } else if(tap.condition==0) tap.early=values;
            else if(tap.condition==1) tap.hold=values;
            else if(tap.condition<=6){
                check(tap.hold==values,"Recipient drift before patch");
                if(tap.condition==2 || tap.condition==4)
                    std::copy_n(tap.early.begin(),dim,values.begin());
                if(tap.condition==3 || tap.condition==4)
                    std::copy(tap.early.begin()+dim,tap.early.end(),values.begin()+dim);
                if(tap.condition!=6) ggml_backend_tensor_set(t,values.data(),0,full*sizeof(float));
            }
        }
"""
LOAD = """
    check(batch,"No input batch");
    std::vector<llama_adapter_lora *> adapters;
    for(int idx: {2,5,6,7,8,9,10,11}){
        auto *a=llama_adapter_lora_init(model,argv[idx]);
        check(a!=nullptr,"Failed adapter load"); adapters.push_back(a);
    }
    const int choice[]={0,1,1,1,1,1,1,2,3,4,5,6,7};
    float scale=1;
"""
LOOP = """
        state.length=n;
        for(int arm=0;arm<13;arm++){
        state.condition=arm;
        if(arm==0 || choice[arm]!=choice[arm-1]){
            auto *a=adapters[choice[arm]];
            check(llama_set_adapters_lora(ctx,&a,1,&scale)==0,"Cannot set adapter");
        }
"""


def width(w):
    e.key(w, e.EARLY)
    return e.p.FULL if w == e.WIDE else e.p.WIDTH


def exe(w):
    return ROOT / ("layer-" + w)


def source(w):
    text = trace.source()
    head = text.index("    auto *adapter =")
    text = text[:head] + LOAD + text[text.index("    int count;", head) :]
    if len(FILES) != 8 or len(ORDER) != 13:
        raise ValueError("Check adapter mapping")
    for old, new in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {width(w)},"),
        (
            "llama_model_n_layer(model) == 26",
            "llama_model_n_layer(model) == 26 && llama_model_n_embd(model)==dim",
        ),
        ("struct Capture {", "struct Capture {" + MEMBERS),
        ("check(argc == 5", "check(argc == 12"),
        (
            "        ggml_backend_tensor_get(t, tap.last",
            CHECK + "        ggml_backend_tensor_get(t, tap.last",
        ),
        ("        state.count = 0;", LOOP + "        state.count = 0;"),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        ("        if (j == 0 ||", "        }\n        if (j == 0 ||"),
    ]:
        if text.count(old) != 1:
            raise ValueError("Changed boundary: " + old)
        text = text.replace(old, new)
    return text


def cfg():
    return {
        "driver": checksum(SCRIPT),
        "reference": read(trace.BUILD)["digest"],
        "program": [digest(source(w)) for w in e.WIDTHS],
    }


def built(file=BUILT):
    data = c.load(file, cfg())
    for w in e.WIDTHS:
        if (
            exe(w).with_suffix(".cpp").read_text() != source(w)
            or checksum(exe(w)) != data[w]
        ):
            raise ValueError("Unexpected swap executable")
    return data


def build():
    if BUILT.exists():
        return built()
    trace.built()
    ROOT.mkdir(exist_ok=True, parents=True)
    info = {}
    for w in e.WIDTHS:
        binary = exe(w)
        code = binary.with_suffix(".cpp")
        code.write_text(source(w))
        c.trace.v.runner.BUILD.build(code, binary)
        info[w] = checksum(binary)
    c.save(BUILT, cfg(), info, built)


def job():
    from campaign import Work

    return Work(
        "sort-patch-build",
        BUILT,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name),
        (trace.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
