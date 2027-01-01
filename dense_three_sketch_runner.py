"""Map k block-13 projections to eight gate/value changes with a small output matrix."""

from functools import cache
from pathlib import Path

import dense_three_local_runner as prior
import dense_three_sketch_capture as capture
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = capture.ROOT / "merged"
LOGIC, TOOLS, KINDS = prior.LOGIC, prior.TOOLS, prior.KINDS


def program(kind):
    code = prior.program(kind)
    start = code.index("    int32_t ng=0, nu=0;")
    stop = code.index("    void measure(", start)
    code = (
        code[:start]
        + """
    int32_t rank=0;
    std::vector<float> delta, mix;
    std::array<double,8> shift{};
    std::array<double,4> gate0{}, up0{};
    bool initial=false, merged=false;
    int seen=0;

    void read_delta(std::ifstream &f) {
        int32_t marker=0;
        f.read(reinterpret_cast<char*>(&marker),sizeof(marker));
        f.read(reinterpret_cast<char*>(&rank),sizeof(rank));
        check(f && (marker==-8 || marker==-9) && rank>=1 && rank<=8,"Invalid factor dimensions");
        merged=(marker==-9);
        delta.resize(width*rank);
        mix.resize(8*rank);
        f.read(reinterpret_cast<char*>(delta.data()),sizeof(float)*delta.size());
        f.read(reinterpret_cast<char*>(mix.data()),sizeof(float)*mix.size());
        for(float x:delta) check(std::isfinite(x),"Bad input factor");
        for(float x:mix) check(std::isfinite(x),"Bad output factor");
    }

"""
        + code[stop:]
    )
    start = code.index("            shift.fill(0);")
    stop = code.index("        } else {", start)
    code = (
        code[:start]
        + """            shift.fill(0);
            for(int j=0;j<rank;++j) {
                double dot=0;
                for(int i=0;i<width;++i) dot+=double(x[i])*delta[j*width+i];
                for(int i=0;i<8;++i) shift[i]+=dot*mix[8*j+i];
            }
"""
        + code[stop:]
    )
    start = code.index("        double sum=0;", code.index("    double adjustment()"))
    stop = code.index("            double before=", start)
    code = (
        code[:start]
        + """        std::array<double,8> change=shift;
        if(merged) {
            for(int j=0;j<4;++j) {
                change[j]-=gate0[j];
                change[4+j]-=up0[j];
            }
            for(int k=0;k<rank;++k) {
                double dot=0;
                for(int j=0;j<4;++j)
                    dot+=gate0[j]*mix[k*8+j]+up0[j]*mix[k*8+j+4];
                for(int j=0;j<8;++j) change[j]+=dot*mix[k*8+j];
            }
        }
        double sum=0;
        for(int j=0;j<4;++j) {
            double g=gate0[j], u=up0[j];
            double dg=change[j], du=change[4+j];
"""
        + code[stop:]
    )
    if "ng==" in code or "nu==" in code or code.count("llama_process(ctx,") != 1:
        raise ValueError("Unexpected decoder")
    return code


@cache
def native(kind):
    z = isolated(prior)
    z.ROOT, z.SCRIPT, z.program = ROOT, SCRIPT, program
    return z.native(kind)


def job():
    from campaign import Work

    return Work(
        "sketch-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        tuple(prior.native(k).BUILD for k in KINDS),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for k in KINDS:
            native(k).build()
            native(k).built()
            print("Verified low-rank decoder", k, flush=True)
