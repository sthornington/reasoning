"""Intervene on all prompt and continuation positions before the down projections."""

import sys
from functools import cache
from pathlib import Path

import dense_three_early_rank as rank
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
local = rank.fit.local
prior = local.runner
ROOT = rank.states.ROOT / "causal"
READY = ROOT / "masks.json"
LOGIC, TOOLS = KINDS = prior.KINDS
BASE, RESET = "original", "restore"
EDITS = {
    a + str(n): (a, n)
    for n in (53, 106, 26)
    for a in (rank.PAIRED, rank.CONTROL, rank.PLAIN, rank.ENERGY)
}
ORDER = (BASE, *EDITS, RESET)


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown intervention")
    return ROOT / ((BASE if a == RESET else a) + ".head")


def deployment(a):
    head(a)
    return local.deployment(local.FULL)


def config():
    return {
        "script": checksum(SCRIPT),
        "sources": [checksum(z.SCRIPT) for z in (rank, rank.states, local, prior)],
        "selection": read(rank.READY)["digest"],
        "head": checksum(local.head(local.FULL)),
        "dimensions": list(rank.SIZES),
    }


def flags(groups):
    data = bytearray(sum(rank.SIZES))
    for i, k in groups:
        if i not in range(len(rank.SIZES)) or k not in range(rank.SIZES[i]):
            raise ValueError("Bad group")
        j = sum(rank.SIZES[:i]) + k
        if data[j]:
            raise ValueError("Repeated group")
        data[j] = 1
    return bytes(data)


def materials():
    selection = rank.checked()
    raw = local.head(local.FULL).read_bytes()
    return {
        BASE: raw + flags([]),
        **{k: raw + flags(selection[arm][str(n)][0]) for k, (arm, n) in EDITS.items()},
    }


def checked(file=READY):
    doc = local.STORE.load(file, config())
    expected = materials()
    if doc["files"] != {k: checksum(head(k)) for k in expected} or any(
        head(k).read_bytes() != v for k, v in expected.items()
    ):
        raise ValueError("Changed intervention flags")
    return doc


def write():
    if READY.exists():
        return checked()
    local.checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    data = materials()
    for k, v in data.items():
        head(k).write_bytes(v)
    doc = {"files": {k: checksum(head(k)) for k in data}}
    local.STORE.save(READY, config(), doc, checked)


METHODS = """
    int layer=0;
    size_t used=0;
    std::array<unsigned char,COUNT> drop{};
    std::vector<float> buffer;
    void mask(ggml_tensor *t) {
        constexpr int sizes[]={SIZES};
        const size_t groups=sizes[layer++];
        const size_t channels=groups*256;
        const size_t n=ggml_nelements(t);
        check(t->type==GGML_TYPE_F32 && size_t(t->ne[0])==channels &&
              ggml_is_contiguous(t) && n>=channels && n%channels==0 &&
              used+groups<=drop.size(),"Invalid masking site");
        // Keep the read and write in both the identity and treatment arms.
        buffer.resize(n);
        ggml_backend_tensor_get(t,buffer.data(),0,n*sizeof(float));
        for(size_t i=0;i<groups;i++) if(drop[used+i])
            for(size_t j=0;j<n;j+=channels)
                std::fill_n(buffer.data()+j+i*256,256,0.0f);
        ggml_backend_tensor_set(t,buffer.data(),0,n*sizeof(float));
        used+=groups;
    }
"""


def program(kind):
    if kind not in KINDS:
        raise ValueError("Unexpected mask decoder")
    text = prior.program(kind)
    methods = METHODS.replace("COUNT", str(sum(rank.SIZES))).replace(
        "SIZES", ",".join(map(str, rank.SIZES))
    )
    for src, dst in (
        ("    int stage=0;", methods + "    int stage=0;"),
        (
            "read_head(f); read_delta(f);",
            """read_head(f); read_delta(f);
        f.read(reinterpret_cast<char*>(drop.data()),drop.size());
        for(auto v:drop) check(v<=1,"Bad drop flag");""",
        ),
        (
            "    if(ask) return read || write || address || query || norm || gate || up;",
            """    const bool early=head.layer<13 && t->name=="ffn_swiglu-"+std::to_string(head.layer);
    if(ask) return early || read || write || address || query || norm || gate || up;
    if(early) {head.mask(t); return true;}""",
        ),
        (
            "bridge.stage=0; bridge.slot=-2;",
            "bridge.layer=0; bridge.used=0; bridge.stage=0; bridge.slot=-2;",
        ),
        (
            "check(p && bridge.stage==2,",
            "check(p && bridge.stage==2 && bridge.layer==13 && bridge.used==bridge.drop.size(),",
        ),
    ):
        if text.count(src) != 1:
            raise ValueError("Unrecognized decoder " + src)
        text = text.replace(src, dst)
    return text


@cache
def native(kind):
    z = isolated(prior.base.fresh.logic.native)
    z.ROOT = ROOT / kind
    z.EXE, z.BUILD = z.ROOT / "mask", z.ROOT / "native.json"
    z.SCRIPT, z.program = SCRIPT, lambda: program(kind)
    built = z.built
    z.built = lambda file=z.BUILD: built(file)
    return z


def jobs():
    from campaign import Work

    def command(step):
        return (
            "flock",
            ".local/early-products.lock",
            "python3",
            "-B",
            SCRIPT.name,
            step,
        )

    yield Work(
        "early-mask-build",
        native(TOOLS).BUILD,
        command("build"),
        (prior.native(TOOLS).BUILD,),
    )
    yield Work(
        "early-mask-prepare", READY, command("prepare"), (rank.READY, local.READY)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            for kind in KINDS:
                native(kind).build()
                native(kind).built()
                print("Verified intervention decoder", kind, flush=True)
        elif sys.argv[1:] == ["prepare"]:
            write()
        else:
            raise ValueError("Unknown mask operation")
