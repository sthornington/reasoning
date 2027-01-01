"""Change only the last position at layer 22 and measure both offered tokens."""

from pathlib import Path

import dense_scale_verdict_work as v
from binding_portable import checksum
from skills_probe import digest

w, d, j = v.w, v.d, v.j
ROOT = v.ROOT / "native"
SCRIPT = Path(__file__)
BUILD = ROOT / "compiled.json"
EXE = ROOT / "measure"
PAIRS = (*v.suffix.CODES["ab"][1], *v.suffix.CODES["word"][1])


def code():
    text = d.h.stage().code(d.SOURCE)
    tokens = ", ".join(f"p[{x}]" for pair in PAIRS for x in pair)
    for old, new in [
        ("argc == 5", "argc == 6"),
        (
            "struct Capture {",
            """struct Capture {
    std::array<float, dim> change;
""",
        ),
        (
            "        tap.site++;",
            """        if(s==45) {
            auto &value=tap.last[s];
            bool modified=false;
            for(int i=0;i<dim;++i){
                check(std::isfinite(tap.change[i]),"Bad residual change");
                if(tap.change[i]!=0){ modified=true; value[i]+=tap.change[i]; }
            }
            if(modified) ggml_backend_tensor_set(t,value.data(),(ggml_nelements(t)-dim)*sizeof(float),dim*sizeof(float));
        }
        tap.site++;""",
        ),
        (
            "    int count;",
            """    std::ifstream shifts(argv[5],std::ios::binary);
    check(bool(shifts), "Missing shifts");
    int count;""",
        ),
        (
            "        int n;",
            """        shifts.read(reinterpret_cast<char*>(state.change.data()),dim*sizeof(float));
        check(bool(shifts),"Short intervention");
        int n;""",
        ),
        (
            "    raw.close();",
            """    check(shifts.peek()==EOF,"Extra interventions");
    raw.close();""",
        ),
        (
            "p[1349], p[1398], p[1359], p[1407], p[57445], p[14089], p[19267], p[1488]",
            tokens,
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Missing site " + old)
        text = text.replace(old, new)
    return text


def config():
    return {"driver": checksum(SCRIPT), "code": digest(code()), "parent": d.h.built()}


def checked(file=BUILD):
    value = j.c.load(file, config())
    if value != checksum(EXE):
        raise ValueError("Changed native program")
    return value


def build():
    if BUILD.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    src = EXE.with_suffix(".cpp")
    src.write_text(code())
    d.h.stage().z.RUNNER.build(src, EXE)
    j.c.save(BUILD, config(), checksum(EXE), checked)


def job():
    from campaign import Work

    return Work(
        "verdict-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (d.h.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
