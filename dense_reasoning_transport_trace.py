"""Record the deployed student's last gated vector on the original training prefixes."""

import subprocess
import sys
from functools import cache
from pathlib import Path

import dense_reasoning_swap_analysis as analysis
import rule_timed
from binding_portable import checksum
from width_study import read

probe, pack, b, r = analysis.probe, analysis.pack, analysis.b, analysis.r
SCRIPT = Path(__file__)
ROOT = probe.root / "training"
INPUT = ROOT / "inputs.json"
DONE = ROOT / "verified.json"
SRC = ROOT / "train.cpp"
EXE = ROOT / "capture"
DATA = ROOT / "native.bin"
STEPS = pack.trace.SPLITS[0]


@cache
def config():
    analysis.checked()
    return {
        "driver": checksum(SCRIPT),
        "inputs": pack.fit.config(),
        "previous": read(analysis.DONE)["digest"],
        "parent": probe.config(),
    }


def ids_checked(file=None):
    values = b.ref.STORE.load(file or INPUT, config())
    if len(values) != STEPS or any(
        not 4 < len(row) <= 512
        or row[:2] != [1, 17]
        or any(type(v) is not int or not 0 <= v < 131072 for v in row)
        for row in values
    ):
        raise ValueError("Unexpected training inputs")
    return values


def row_inputs(full, labels):
    # Last prefix predicts EOS. Earlier prefixes predict the next content token.
    start = len(full) - len(labels) + 1
    if start <= 0 or full[start:] != labels[:-1]:
        raise ValueError("Different teacher history")
    return [full[:i] for i in range(start, len(full) + 1)]


def inputs():
    from transformers import AutoTokenizer

    cfg = config()
    if INPUT.exists():
        return ids_checked()
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL),
        padding_side="left",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    data = []
    for _, full, labels in pack.fit.tokens.encoded(tok):
        data.extend(row_inputs(full, labels))
    ROOT.mkdir(exist_ok=True, parents=True)
    b.ref.STORE.save(INPUT, cfg, data, ids_checked)
    return ids_checked()


def source():
    # Keep the probe's exact input, callback and context code. No donor or answer IDs.
    base = probe.CPP.read_text()
    start = base.index("    verify(argc==4")
    output = base.index("    std::ofstream out(")
    stop = base.index("        auto original=evaluate(")
    end = base.index("    std::string extra;")
    code = (
        base[:start]
        + """    verify(argc==3,"Expected model and output");
"""
        + base[output:stop].replace("argv[3]", "argv[2]").replace("row<Rows", "row<744")
        + """
        auto result=evaluate(nullptr);
        auto v=tap.x;
        if (row%48==0) {
            verify(evaluate(nullptr)==result && v==tap.x,"Inconsistent activation");
            std::cout<<"Verified training input "<<row<<std::endl;
        }
        out.write(reinterpret_cast<const char *>(v.data()),sizeof(v));
        verify(bool(out),"Missing training activation");
    }
"""
        + base[end:]
    )
    if "row<744" not in code or "donors[" in code:
        raise ValueError("Mismatched probe")
    return code


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    if (
        SRC.read_text() != source()
        or DATA.stat().st_size != STEPS * r.WIDTH * 4
        or doc
        != {
            "program": checksum(EXE),
            "rows": read(INPUT)["digest"],
            "data": checksum(DATA),
        }
    ):
        raise ValueError("Changed activation capture")
    return doc


def collect():
    if DONE.exists():
        return checked()
    cfg = config()
    tokens = ids_checked()
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    with probe.runtime.temporary_model(probe.BASE) as (model, sha):
        if sha != cfg["parent"]["models"][probe.BASE]:
            raise ValueError("Different deployment")
        tmp = DATA.with_suffix(".partial")
        lines = "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in tokens)
        subprocess.run([EXE, model, tmp], text=True, input=lines, check=True)
        tmp.replace(DATA)
    doc = {
        "program": checksum(EXE),
        "rows": read(INPUT)["digest"],
        "data": checksum(DATA),
    }
    b.ref.STORE.save(DONE, cfg, doc, checked)
    return checked()


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-transport-inputs",
        INPUT,
        ("bash", "run-reasoning-transport-inputs"),
        (analysis.DONE,),
    )
    yield Work(
        "reasoning-transport-trace",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, "trace"),
        (INPUT,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["trace"]:
            collect()
        else:
            print("Verified training prefixes", len(inputs()))
