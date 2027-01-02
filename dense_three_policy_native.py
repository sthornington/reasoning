"""Observe the 15-block body or apply one fixed nine-way projection on each turn."""

import struct
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_policy_panel as p
from binding_portable import checksum
from dense_action_parent import isolated
from memory_watch import prepare_student
from width_study import read

SCRIPT = Path(__file__)
prior, n = p.prior, p.prior.native
runner = n.runner
z = prior.z
ROOT = p.ROOT / "projection"
MODELS = (z.plan.BASE, "joint64")
D = 2816
K = 9
SITES = n.LAYERS
HEAD = 4 + 4 * K * (D + 1)
FLOATS = struct.Struct("<9d")
STORE = prior.STORE
CORE = r"""
    const bool capture=mode=="capture";
    int layer=-1;
    std::array<std::array<float,width+1>,9> weights{};
    if(!capture) {
        std::ifstream f(mode,std::ios::binary);
        f.read(reinterpret_cast<char*>(&layer),sizeof(layer));
        f.read(reinterpret_cast<char*>(weights.data()),sizeof(weights));
        check(f && f.peek()==EOF && layer>=0 && layer<15,"Bad action head");
        for(auto &w:weights) for(float x:w) check(std::isfinite(x),"Bad weights");
    }
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<rows;++j) {
        auto ids=unpack();
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        int n=int(ids.size());
        for(int i=0;i<n;++i) add(batch,ids[i],i,i==n-1);
        probe.count=0;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"Action decode failed");
        check(llama_get_logits_ith(ctx,-1) && probe.count==15,"Skipped layer");
        if(capture) {
            for(auto &state:probe.values) {
                double sum=0;
                for(float x:state) sum+=double(x)*x;
                check(sum>0 && std::isfinite(sum),"Invalid projection features");
                raw.write(reinterpret_cast<const char*>(state.data()),sizeof(state));
            }
        } else {
            const auto &r=probe.values[layer];
            double norm=0;
            for(float x:r) norm+=double(x)*x;
            check(norm>0 && std::isfinite(norm),"Bad residual");
            norm=std::sqrt(norm);
            std::array<double,9> scores;
            for(int c=0;c<9;++c) {
                double s=0;
                for(int i=0;i<width;++i) s+=double(weights[c][i])*r[i];
                scores[c]=s/norm+weights[c][width];
                check(std::isfinite(scores[c]),"Bad decision");
            }
            raw.write(reinterpret_cast<const char*>(scores.data()),sizeof(scores));
        }
        check(bool(raw),"Action write failed");
    }
"""


def program(kind):
    s = n.program(kind)
    begin = s.index("    const char *labels[]")
    middle = s.index("    using Request", begin)
    end = s.index("    auto score=", middle)
    tail = s.index("    double elapsed=", end)
    s = s[:begin] + s[middle:end] + CORE + s[tail:]
    for a, b in [
        (
            'check(mode=="on" || mode=="off","Unknown adapter arm");',
            'check(!mode.empty(),"Missing policy");',
        ),
        ('mode=="off" || llama_set_adapters_lora', "llama_set_adapters_lora"),
    ]:
        if s.count(a) != 1:
            raise ValueError("Unknown inference code")
        s = s.replace(a, b)
    return s


backend = isolated(runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(runner.TOOLS)


def marker(c):
    if c not in MODELS:
        raise ValueError("Invalid model")
    return ROOT / c / "train.json"


def hashes(path):
    return [checksum(path.with_suffix(s)) for s in (".ids", ".bin")]


def config(c):
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "panel": checksum(p.SCRIPT),
        "cases": p.validate(),
        "model": z.export.engine().deployment(c)[1],
        "prior": read(prior.marker(c, prior.RESET))["digest"],
        "source": checksum(prior.SCRIPT),
    }


def check_rows(path, size, count):
    repeats = z.trial.stage.b.d.source.repeats(count)
    ids = [
        list(map(int, r.split()))
        for r in path.with_suffix(".ids").read_text().splitlines()
    ]
    if (
        len(ids) != count + len(repeats)
        or len(set(map(tuple, ids[:count]))) != count
        or ids[count:] != [ids[i] for i in repeats]
        or any(
            r[:2] != [1, 17] or not 6 < len(r) < 488 or min(r) < 0 or max(r) >= 131072
            for r in ids
        )
    ):
        raise ValueError("Unmatched activation requests")
    with path.with_suffix(".bin").open("rb") as f:
        if f.seek(0, 2) != size * len(ids) + 16:
            raise ValueError("Unexpected action file length")
        f.seek(-16, 2)
        sec, rss = prior.STATS.unpack(f.read(16))
        if not 0 < sec < 3600 or not 0 < rss < 1e9:
            raise ValueError("Wrong performance data")
        for j, i in enumerate(repeats, count):
            f.seek(i * size)
            expected = f.read(size)
            f.seek(j * size)
            if f.read(size) != expected:
                raise ValueError("Unstable replay")
    return ids[:count], sec, rss / 1024


def collect(path, files, seq, head):
    path.parent.mkdir(parents=True, exist_ok=True)
    v = [prior.encode(r) for r in seq]
    extra = z.trial.stage.b.d.source.repeats(len(v))
    prepare_student([SCRIPT.name])
    tmp, _ = z.trial.prior.parent.prior.h.s.old.t.t.execute(
        11, files, v + [v[i] for i in extra], native.EXE, path, head
    )
    Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
    tmp.replace(path.with_suffix(".bin"))


@cache
def checked(c, file=None):
    dest = marker(c)
    if STORE.load(file or dest, config(c)) != hashes(dest):
        raise ValueError("Changed features")
    rows, _, _ = check_rows(dest, D * SITES * 4, 384)
    ref = prior.paths(c, prior.RESET)[1]
    initial = [list(map(int, r.split())) for r in ref.read_text().splitlines()]
    lookup = dict(
        zip((tuple(x) for g in prior.groups() for x in g), initial, strict=True)
    )
    if rows != [
        lookup[tuple(prior.encode(s))] for s in p.all_requests(p.panel(p.TRAIN))
    ]:
        raise ValueError("Different discovery tokenization")
    return dest.with_suffix(".bin")


def run(c):
    dest = marker(c)
    if dest.exists():
        return checked(c)
    cfg = config(c)
    with z.export.engine().active(c) as files:
        collect(dest, files, p.all_requests(p.panel(p.TRAIN)), "capture")
    STORE.save(dest, cfg, hashes(dest), lambda f: checked(c, f))
    print("Verified 384 training activations", c, flush=True)


def jobs():
    yield replace(
        n.job(),
        key="actions-build",
        marker=native.BUILD,
        command=(*n.job().command[:-2], SCRIPT.name, "build"),
        requires=(n.native.BUILD,),
    )
    starter = z.trial.prior.job()
    for c in MODELS:
        yield replace(
            starter,
            key=f"actions-states-{c}",
            marker=marker(c),
            command=(*starter.command[:-2], SCRIPT.name, c),
            requires=(native.BUILD, prior.marker(c, prior.RESET)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        else:
            run(*sys.argv[1:])
