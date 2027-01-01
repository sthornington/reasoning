"""Collect compact address vectors and name-continuation states on development data."""

import sys
from functools import cache
from pathlib import Path

import dense_three_request_data as data
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

cross, t = data.cross, data.t
SCRIPT = Path(__file__)
ROOT = data.ROOT / "capture"
BUILD, EXE, READY = ROOT / "native.json", ROOT / "record", ROOT / "inputs.json"
W = 2816
N = 1296
STRIDE = 4 * (6 * W + 6)
DUPS = t.b.d.source.repeats(N)


def program():
    code = cross.prior.x.program(t.MAIN)

    def patch(a, b):
        nonlocal code
        if code.count(a) != 1:
            raise ValueError("Changed recording site")
        code = code.replace(a, b)

    patch(
        "    int slot=-2;",
        """    int slot=-2;
    std::vector<float> keys_at;
    std::array<float,8448> terminal{};""",
    )
    patch(
        "                else scores.push_back(project(a.data()+i,keys));",
        """                else {
                    keys_at.insert(keys_at.end(),a.data()+i,a.data()+i+width);
                    scores.push_back(project(a.data()+i,keys));
                }""",
    )
    patch(
        "            decision=project(v.data(),queries);",
        "            terminal=v; decision=project(v.data(),queries);",
    )
    patch("        int n;", "        int n,kind,pos[6]={};")
    patch(
        "bool(std::cin >> n) && n > 4",
        "bool(std::cin >> n >> kind >> pos[0] >> pos[1] >> pos[2]) && (n-=4)>4",
    )
    a = code.index("        std::vector<llama_token> reply;")
    b = code.index("        check(bool(raw)", a)
    return (
        code[:a]
        + """
        bridge.stage=0; bridge.slot=-2; bridge.keys_at.clear();
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)==0
              && bridge.mode==4 && bridge.stage==2 && bridge.slot!=-2
              && bridge.scores.size()==size_t(n) && bridge.keys_at.size()==size_t(n)*width,
              "Missing compact positions");
        float scores[6]={};
        if(kind==1) {
            check(pos[0]>0 && pos[0]<pos[1] && pos[1]<pos[2] && pos[2]+7<n,"Invalid dates");
            for(int k=3;k<6;++k) {
                int best=-1;
                for(int i=0;i<n;++i) {
                    if(std::find(pos,pos+k,i)!=pos+k) continue;
                    if(best<0 || bridge.scores[i][2]>bridge.scores[best][2]) best=i;
                }
                pos[k]=best;
            }
            for(int k=0;k<6;++k) {
                scores[k]=bridge.scores[pos[k]][2];
                raw.write(reinterpret_cast<const char*>(bridge.keys_at.data()+pos[k]*width),width*4);
            }
        } else {
            check(!kind,"Unknown request");
            raw.write(reinterpret_cast<const char*>(bridge.terminal.data()),8448*4);
            std::array<float,8448> zero{};
            raw.write(reinterpret_cast<const char*>(zero.data()),8448*4);
            constexpr int dims[6]={4,14,18,22,6,24};
            for(int k=0;k<6;++k) scores[k]=bridge.decision[dims[k]];
        }
        raw.write(reinterpret_cast<const char*>(scores),sizeof(scores));
"""
        + code[b:]
    )


@cache
def runner():
    z = isolated(cross.gate)
    z.ROOT, z.SCRIPT, z.BUILD, z.EXE, z.program = ROOT, SCRIPT, BUILD, EXE, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


@cache
def records():
    doc = data.checked()
    qs = data.questions(doc["names"], False)
    out = []
    for q, (seq, y, places) in zip(qs, doc["train"], strict=True):
        if q["kind"] == data.WEB:
            # Include all but the final month digit. Earlier keys remain causal.
            out.append(([1, *places, *seq, *y[:9]], q["index"], q["width"], 0))
        else:
            for j in range(1, q["width"] + 1):
                want = 22 if j == q["width"] else (14 if j == 1 else 18)
                out.append(([0, *places, *seq, *y[: 2 + j]], want, q["width"], j))
    if (
        len(out) != N
        or len({tuple(x[0][4:]) for x in out}) != N
        or sum(x[0][0] for x in out) != 432
        or max(len(x[0]) for x in out) >= 492
    ):
        raise ValueError("Incomplete development sample")
    return out


def config():
    return {
        "driver": checksum(SCRIPT),
        "build": runner().built(),
        "source": read(data.READY)["digest"],
        "examples": digest(records()),
        "model": cross.prior.trial.deployment()[1],
        "head": cross.fit.checked()["files"][cross.fit.BOTH],
    }


def checked(file=READY):
    doc = t.j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    if (
        raw.stat().st_size != STRIDE * (N + len(DUPS)) + t.b.STATS.size
        or checksum(raw) != doc["sha"]
        or not 0 < doc["seconds"] < 7200
    ):
        raise ValueError("Unexpected training records")
    with raw.open("rb") as source:

        def sample(i):
            source.seek(i * STRIDE)
            return source.read(STRIDE)

        for i, j in enumerate(DUPS, N):
            if sample(i) != sample(j):
                raise ValueError("Non-reproducible hidden state")
    return raw


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, _ = cross.prior.trial.deployment()
    head = cross.fit.path(cross.fit.BOTH)

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["head"]:
            raise ValueError("Changed original readout")

    verify()
    seq = [row[0] for row in records()]
    tmp, sec = t.t.execute(n, files, seq + [seq[i] for i in DUPS], EXE, READY, head)
    verify()
    raw = tmp.replace(READY.with_suffix(".bin"))
    t.j.c.save(READY, cfg, {"sha": checksum(raw), "seconds": sec}, checked)
    print("Verified date and name states", N, flush=True)


def jobs():
    from campaign import Work

    yield data.job()
    yield Work(
        "request-trace-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (cross.BUILD,),
    )
    yield Work(
        "request-trace",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, data.READY, cross.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            runner().build()
            runner().built()
        else:
            run()
