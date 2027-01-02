"""Blinded first-step queries and keys from all paired prompts, without answer prefixes."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_retrieve as experiment
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
k, t, n = experiment.k, experiment.t, experiment.n
z, q = t.z, t.q
ROOT = k.ROOT / "query"
DONE = ROOT / "held" / "verified.json"
STRIDE = k.MAXLEN * n.D * 2 + 4 * n.D


def program(kind):
    src = k.program(kind)
    a = src.index("    const bool capture=")
    b = src.index("    double elapsed=", a)
    src = (
        src[:a]
        + r"""
    check(depth==11 && mode=="keys" && !gpu,"Expected CPU prompt replay");
    probe.depth=depth;
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<rows;++j) {
        auto ids=unpack();
        llama_memory_clear(llama_get_memory(ctx),true);
        llama_batch_ext_clear(batch);
        int size=int(ids.size());
        for(int i=0;i<size;++i) add(batch,ids[i],i,i==size-1);
        probe.count=0;
        probe.length=size;
        probe.save=&raw;
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0 && probe.count==11,"Prompt capture failed");
        const auto &state=probe.values[10];
        raw.write(reinterpret_cast<const char*>(state.data()),sizeof(state));
        check(bool(raw),"Incomplete capture");
        if(j%32==0)std::cout<<"Captured "<<j+1<<" of "<<rows<<std::endl;
    }
"""
        + src[b:]
    )
    return k.patch(src, [("(i==4 || i==9)", "i==9")])


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)
runner = isolated(t.trace)
runner.b = SimpleNamespace(native=native)


def config():
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "training": checksum(k.SCRIPT),
        "decoder": checksum(t.trace.SCRIPT),
        "body": q.t.checked(q.t.GPU)[z.EDGE][0],
        "tasks": q.validate(),
    }


def prompts():
    return [x.prompt for s in q.TEST for x in q.panel(s)]


@cache
def checked(file=DONE):
    if n.STORE.load(file, config()) != n.hashes(DONE):
        raise ValueError("Changed held cases")
    ids = n.check_rows(DONE, STRIDE, len(prompts()))[0]
    baseline = t.checked(t.GPU, t.SHORT)
    if ids != [v for s in q.TEST for v in baseline[s][3][: len(q.panel(s))]]:
        raise ValueError("Replayed prompts differ")
    return ids


def run():
    if DONE.exists():
        return checked()
    cfg = config()
    with (
        z.export.engine().active(z.f.MODEL) as files,
        z.opened(files, z.EDGE) as (paths, body),
    ):
        if body != cfg["body"]:
            raise ValueError("Wrong model")
        result = runner.execute(DONE, paths, prompts(), "keys")
    n.STORE.save(DONE, cfg, result, checked)
    print("Verified held activations", len(checked()))


def jobs():
    a, b = k.jobs()
    yield replace(
        a,
        key="receipts-open-held-build",
        marker=native.BUILD,
        command=(*a.command[:-2], SCRIPT.name, "build"),
        requires=(k.native.BUILD,),
    )
    yield replace(
        b,
        key="receipts-open-held",
        marker=DONE,
        command=(*b.command[:-1], SCRIPT.name),
        requires=(native.BUILD, t.marker(t.GPU, t.RESTORE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        elif not sys.argv[1:]:
            run()
        else:
            raise ValueError("Unhandled held activation job")
