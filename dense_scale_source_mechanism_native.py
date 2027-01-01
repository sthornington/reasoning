"""Run matched prompt swaps without modifying the model or the existing probe."""

from pathlib import Path

import dense_scale_source_card as card
from binding_portable import checksum
from skills_probe import digest

native = card.s.native
ROOT = card.ROOT / "exchange"
SCRIPT = Path(__file__)
BUILD = ROOT / "compiled.json"
EXE = ROOT / "compare"
LAYERS = (5, 24, 14, 22)


def code():
    src = native.CPP.read_text()

    def replace(start, end, new):
        nonlocal src
        a = src.index(start)
        b = src.index(end, a)
        src = src[:a] + new + src[b:]

    replace(
        "    Values pre,",
        "    void tap",
        """    Values pre[2], endpoint[2], tmp;
    std::string before_name, after_name;
""",
    )
    replace(
        "        if (file == 0 && mask < 0)",
        "            check(tmp == endpoint",
        """        if (mask < 0) {
            for (float f : tmp) check(std::isfinite(f), "Invalid state");
            (before ? pre[file] : endpoint[file]) = tmp;
            if (file==1 && !before) {
                check(std::equal(tmp.begin(),tmp.begin()+edge[1]*dim,endpoint[0].begin()),
                      "Changed prefix before the first difference");
            }
        } else if (before) {
            check(tmp == pre[file], "Upstream drift");
        } else {
""",
    )
    replace(
        "    bool before =",
        "    if (ask)",
        """    const auto &state=*static_cast<Swap *>(data);
    bool before=state.before_name==t->name;
    bool after=state.after_name==t->name;
""",
    )
    replace(
        "std::vector<int> prompt",
        "int main(",
        """}

""",
    )
    replace(
        "    llama_adapter_lora *adapters",
        "    for (int j = 0;",
        """    auto *adapter = llama_adapter_lora_init(model, argv[2]);
    float scale=1;
    check(batch && adapter && llama_set_adapters_lora(ctx,&adapter,1,&scale)==0, "Adapter failure");
    int layer=std::stoi(argv[5]);
    check(layer>=0 && layer<=24,"Wrong site");
    state.before_name="ffn_inp-"+std::to_string(layer);
    state.after_name="l_out-"+std::to_string(layer);
    int count=read(1,512);
""",
    )
    replace(
        "        int length =",
        "        llama_batch_ext_clear",
        """        int len=read(16,1024);
        check(len%2==0,"Mismatched requests");
        int n=len/2;
        std::vector<int> prompts[2];
        for (auto &ids:prompts)
            for (int i=0;i<n;i++) ids.push_back(read(0,vocab-1));
        int lo=n,hi=0;
        for (int i=0;i<n;i++) if (prompts[0][i]!=prompts[1][i]) {
            lo=std::min(lo,i);hi=i+1;
        }
        check(lo>1 && lo<hi && hi<n-1,"Invalid span");
        state.edge={0,lo,hi,n-1,n};
        int active=-1;
        auto run = [&](int file, int mask) {
            if (file!=active) {
                active=file;
                const auto &ids=prompts[file];
""",
    )
    replace(
        "        auto run = [&](int file, int mask) {\n            if (active",
        "            state.file = file;",
        """            }
""",
    )
    replace(
        "        check(run(1, 0)",
        "        check(bool(out)",
        """        check(run(1,0)==left,"Reverse exchange failed");
        check(run(1,15)==right,"Second self swap failed");
        for(int k=0;k<8;++k) {
            auto y=run(0,k<<1);
            if (k==0) check(y==left,"First self swap failed");
            if (k==7) check(y==right,"Forward exchange failed");
            auto top=std::max_element(y.begin(),y.end());
            Score rec{std::max(y[19267],y[1488]),std::max(y[57445],y[14089]),float(top-y.begin()),*top};
            out.write(reinterpret_cast<const char *>(rec.data()),sizeof(rec));
        }
        check(run(0,-1)==left,"Rollback failed");
        check(run(1,-1)==right,"Donor rollback failed");
""",
    )
    return (
        src.replace(
            "at layer 22 on one GPU, with the two real adapters",
            "on two prompts with identical lengths",
        )
        .replace("threads, second adapter", "threads, layer")
        .replace("Invalid layer 22 boundary", "Invalid residual")
    )


def config():
    return {
        "driver": checksum(SCRIPT),
        "probe": native.checked(),
        "code": digest(code()),
    }


def checked(file=BUILD):
    value = card.j.c.load(file, config())
    if value != checksum(EXE) or EXE.with_suffix(".cpp").read_text() != code():
        raise ValueError("Changed native program")
    return value


def build():
    if BUILD.exists():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = config()
    path = EXE.with_suffix(".cpp")
    path.write_text(code())
    card.h.stage().z.RUNNER.build(path, EXE)
    card.j.c.save(BUILD, cfg, checksum(EXE), checked)


def job():
    from campaign import Work

    return Work(
        "source-mechanism-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (native.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
