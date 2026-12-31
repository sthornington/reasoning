"""Measure next-token KL under reversible reallocations across all 26 blocks."""

import subprocess
from pathlib import Path

import dense_budget_trial as base
from binding_portable import checksum
from skills_probe import digest

e, c = base.e, base.c
ROOT = base.pack.ROOT / "rebalance"
SRC, EXE, BUILD = ROOT / "run.cpp", ROOT / "run", ROOT / "build.json"
PART = Path("dense_rebalance.cpp")


def source():
    text = e.CPP.read_text()
    i = text.index("    Switch gates;")
    j = text.index("    llama_batch_ext_free(batch);", i)
    script = text[:i] + "    evaluate(runner,model);\n" + text[j:]
    return script.replace("int main(", PART.read_text() + "\nint main(", 1)


def spec():
    return {
        "script": checksum(Path(__file__)),
        "runtime": e.runtime(),
        "origin": e.built(),
        "code": digest(source()),
    }


def built(path=None):
    value = c.load(path or BUILD, spec())
    if SRC.read_text() != source() or checksum(EXE) != value["exe"]:
        raise ValueError("Changed native code")
    return value


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    SRC.write_text(source())
    e.m.p.p.BUILD.build(SRC, EXE)
    if subprocess.check_output([EXE], env=e.m.p.env()) != b"Ready\n":
        raise ValueError("Cannot load compiled runner")
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def job():
    from campaign import Work

    return Work(
        "rebalance-build", BUILD, ("python3", "dense_rebalance_native.py"), (e.BUILD,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        build()
