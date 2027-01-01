"""Run fixed last-position residual interventions with exact pre-write and rollback checks."""

from pathlib import Path

import dense_scale_factor_analysis as a
import dense_scale_positions as pos
from binding_portable import checksum
from skills_probe import digest

tr = a.tr
ROOT = tr.ROOT / "causal"
SCRIPT = Path(__file__)
EXE = ROOT / "replay"
BUILD = ROOT / "native.json"
ARMS = ("before", "self", *a.LABELS, "inverse", "all", "back")
BEGIN = """
        check(bool(stream.read(reinterpret_cast<char *>(state.input.data()),sizeof(state.input))),"Missing interventions");
        for(auto &v : state.input)
            for(float x : v) check(std::isfinite(x),"Nonfinite input");
        for(int k=0;k<9;++k) {
        state.arm=k;
        state.writes=0;
"""
CHANGE = """
        if(s==45){
            check(!std::memcmp(tap.last[s].data(),tap.input[0].data(),dim*sizeof(float)),"Recipient drift before change");
            if(tap.arm>0 && tap.arm<8){
                auto start=(ggml_nelements(t)-dim)*sizeof(float);
                auto *value=tap.input[tap.arm-1].data();
                ggml_backend_tensor_set(t,value,start,dim*sizeof(float));
                ggml_backend_tensor_get(t,tap.last[s].data(),start,dim*sizeof(float));
                check(!std::memcmp(tap.last[s].data(),value,dim*sizeof(float)),"Wrong activation write");
                tap.writes++;
            }
        }
"""
END = """
        check(state.writes == int(k>0 && k<8),"Wrong number of interventions");
        if(k==0) state.before=state.values;
        if(k==1 || k==8)
            check(!std::memcmp(state.before.data(),state.values.data(),dim*sizeof(float)),"Normalization changed on self or rollback");
        int winner=int(std::max_element(p,p+vocab)-p);
        raw.write(reinterpret_cast<const char *>(&winner), sizeof(winner));
        check(bool(raw),"Missing winner");
        }
"""


def source():
    text = tr.c.trace.source()
    if (
        ARMS
        != (
            "before",
            "self",
            "mean",
            "premise",
            "instruction",
            "product",
            "inverse",
            "all",
            "back",
        )
        or a.SITES != 53
    ):
        raise ValueError("Changed order of interventions")
    for old, new in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {tr.f.W},"),
        (
            "struct Capture {",
            "struct Capture { int arm=-1,writes=0; std::array<std::array<float, dim>,7> input; std::array<float,dim> before;",
        ),
        ("check(argc == 5", "check(argc == 6"),
        (
            "    int count;",
            '    std::ifstream stream(argv[5],std::ios::binary); check(bool(stream),"No replacements");\n    int count;',
        ),
        ("        state.count = 0;", BEGIN + "        state.count = 0;"),
        ("        tap.site++;", CHANGE + "        tap.site++;"),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.values.data()), dim * sizeof(float));",
            "",
        ),
        ("        if (j == 0 ||", END + "        if (j == 0 ||"),
        (
            "    raw.close();",
            '    check(stream.peek()==std::char_traits<char>::eof() && !stream.bad(),"Trailing interventions");\n    raw.close();',
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Changed capture source")
        text = text.replace(old, new)
    return text


def config():
    return {
        "native": checksum(SCRIPT),
        "code": digest(source()),
        "parent": tr.c.trace.built(),
    }


def built(file=BUILD):
    data = tr.j.c.load(file, config())
    if data != checksum(EXE):
        raise ValueError("Modified native program")
    return data


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    pos.RUNNER.build(cpp, EXE)
    tr.j.c.save(BUILD, config(), checksum(EXE), built)


def job():
    from campaign import Work

    return Work(
        "factor-layer-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (tr.c.trace.BUILD,),
    )


if __name__ == "__main__":
    build()
