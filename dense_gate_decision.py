"""Does the channel identified with partial work matter to autonomous decisions?"""

import subprocess
import sys
from pathlib import Path

import dense_budget_trial as prior
import dense_origin as origin
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, e, c = prior.t, prior.e, prior.c
WIDE = prior.pack.WIDE
ROOT = origin.ROOT / "full"
EXE, CPP, BUILD = ROOT / "run", ROOT / "run.cpp", ROOT / "build.json"
BASE, RESET = "intact", "restore"
CASES = {
    BASE: (),
    "row": (0,),
    "near": (2,),
    "rest": tuple(range(1, 256)),
    "spare2": tuple(i for i in range(256) if i != 2),
    "whole": tuple(range(256)),
    "twin": (8352,),
    "together": (0, 8352),
    RESET: (),
}

PATCH = """
    auto *gate=const_cast<ggml_tensor*>(model->get_tensor("blk.2.ffn_gate.weight"));
    constexpr size_t nrow=8448, stride=1320, bytes=nrow*stride;
    require(gate && gate->type==GGML_TYPE_Q3_K && gate->ne[0]==3072 && gate->ne[1]==nrow &&
            gate->nb[1]==stride && ggml_nbytes(gate)==bytes && ggml_is_contiguous(gate) &&
            gate->buffer && !ggml_backend_buffer_is_host(gate->buffer),"Unexpected physical gate");
    std::vector<unsigned char> original(bytes), expected(bytes), actual(bytes);
    ggml_backend_tensor_get(gate,original.data(),0,bytes);
    expected=original;
    int prev=-1;
    for(int i=3; i<argc; ++i) {
        int row=std::stoi(argv[i]);
        require(row>prev && row<int(nrow),"Invalid selection");
        auto *start=expected.data()+row*stride;
        require(std::any_of(start,start+stride,[](unsigned char b){return b!=0;}),"Empty row");
        std::fill_n(start,stride,0);
        prev=row;
    }
    ggml_backend_tensor_set(gate,expected.data(),0,bytes);
    ggml_backend_tensor_get(gate,actual.data(),0,bytes);
    require(actual==expected,"Gate write failed");
"""

RESTORE = """
    llama_synchronize(ctx);
    ggml_backend_tensor_get(gate,actual.data(),0,bytes);
    require(actual==expected,"Gate changed during generation");
    ggml_backend_tensor_set(gate,original.data(),0,bytes);
    ggml_backend_tensor_get(gate,actual.data(),0,bytes);
    require(actual==original,"Gate restore failed");
"""


def source():
    text = e.CPP.read_text()
    for old, new in [
        (
            'require(argc==3,"Expected model and adapter");',
            'require(argc>=3 && argc<=259,"Expected model, adapter and up to 256 rows");',
        ),
        (
            "    auto cp=llama_context_default_params();",
            PATCH + "    auto cp=llama_context_default_params();",
        ),
        (
            "    llama_batch_ext_free(batch);",
            RESTORE + "    llama_batch_ext_free(batch);",
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError("Unexpected runner")
        text = text.replace(old, new)
    return text


def spec():
    return {
        "native": e.built(),
        "cpp": digest(source()),
        "runtime": e.runtime(),
        "script": checksum(Path(__file__)),
    }


def built(file=None):
    out = c.load(file or BUILD, spec())
    if CPP.read_text() != source() or out != {"exe": checksum(EXE)}:
        raise ValueError("Changed gate experiment")
    return out


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    CPP.write_text(source())
    e.m.p.p.BUILD.build(CPP, EXE)
    if subprocess.check_output([EXE], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Unlinked gate experiment")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(arm, panel):
    if arm not in CASES or panel not in t.PANELS:
        raise ValueError("Invalid intervention")
    return ROOT / panel / (arm + ".json")


def layout(arm, panel):
    marker(arm, panel)
    cfg, files = prior.layout(WIDE, panel)
    cfg.update(
        experiment=spec(),
        build=built(),
        rule=arm,
        original=read(prior.marker(WIDE, panel))["digest"],
        history_selection=read(origin.marker(origin.RESET))["digest"],
        removed=list(CASES[arm]),
    )
    return cfg, files


def checked(arm, panel, file=None):
    cfg, _ = layout(arm, panel)
    doc = c.load(file or marker(arm, panel), cfg)
    ref = prior.checked(WIDE, panel)[1] if arm in (BASE, RESET) else None
    return cfg, doc, t.validate(cfg, doc, ref)


def run(arm, panel):
    dst = marker(arm, panel)
    if dst.is_file():
        return checked(arm, panel)
    cfg, files = layout(arm, panel)
    dst.parent.mkdir(exist_ok=True, parents=True)
    log = dst.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [EXE, *files, *map(str, CASES[arm])],
            env=e.m.p.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        ) as proc,
    ):
        try:
            engine = e.Engine(proc, cfg["switch"])
            data = t.collect(engine, panel)
            engine.send("S\n")
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait():
                raise ValueError("Native shutdown failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Wrong deployment")
    buffers = e.t.p.budgets(text, e.t.b.DUAL, adapter=True)
    data["buffers"] = buffers
    if panel == t.TRANSFER:
        data["catalog"]["buffers"] = buffers
        for run in data["catalog"]["runs"][e.STATIC].values():
            run["data"]["buffers"] = buffers
    c.save(dst, cfg, data, lambda file: checked(arm, panel, file))
    print("Verified complete responses", arm, panel, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "gate-decision-build",
        BUILD,
        ("python3", "dense_gate_decision.py", "build"),
        (e.BUILD, origin.marker(origin.RESET)),
    )
    for panel in t.PANELS:
        for arm in CASES:
            needs = [BUILD, prior.marker(WIDE, panel)]
            if arm != BASE:
                needs.append(marker(BASE, panel))
            if arm == RESET:
                needs.extend(marker(x, panel) for x in CASES if x not in (BASE, RESET))
            if panel == t.TRANSFER:
                needs.append(marker(arm, t.BOUND))
            yield Work(
                f"gate-decision-{panel}-{arm}",
                marker(arm, panel),
                (*t.d.CMD[:-1], "dense_gate_decision.py", arm, panel),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(*sys.argv[1:])
