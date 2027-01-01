"""Capture the inputs to the editable down projection with independent residual checks."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_bridge_capture as bridge
import dense_scale_factor_patch as p
from binding_portable import checksum
from skills_probe import digest
from width_study import read

tr = p.tr
SCRIPT = Path(__file__)
ROOT = tr.ROOT / "down"
BUILD = ROOT / "native.json"
DUP = tr.stage().REPEATS


@cache
def width(m):
    if m not in p.FILES:
        raise ValueError("Unknown target")
    source = tr.d if m.startswith("joint") else tr.d.previous
    return source.writer(m).WIDTHS[22]


@cache
def examples():
    seq = [s for panel in tr.inputs().values() for s in panel]
    if len(seq) != tr.TOTAL:
        raise ValueError("Missing prompts")
    return seq + [seq[i] for i in DUP]


def build_config():
    return {
        "script": checksum(SCRIPT),
        "template": checksum(bridge.SCRIPT),
        "sources": [digest(stage().code(m)) for m in p.FILES],
        "parent": tr.c.trace.built(),
    }


def built(file=BUILD):
    doc = tr.j.c.load(file, build_config())
    if doc != {m: checksum(stage().exe(m)) for m in p.FILES}:
        raise ValueError("Changed feature capture")
    return doc


def build():
    if BUILD.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    z = stage()
    for m in p.FILES:
        cpp = z.exe(m).with_suffix(".cpp")
        cpp.write_text(z.code(m))
        z.z.RUNNER.build(cpp, z.exe(m))
    tr.j.c.save(BUILD, build_config(), {m: checksum(z.exe(m)) for m in p.FILES}, built)


def config(m):
    return {
        "script": checksum(SCRIPT),
        "source": built(),
        "ref": tr.deployment(m)[1],
        "sample": digest(examples()),
        "trace": read(tr.stage().marker(m))["digest"],
        "run": m,
    }


def validate(m, file):
    z = stage()
    bridge_checks().validate(m, file)
    tr.stage().checked(m, verify=True)
    stride = tr.c.trace.stride(tr.c.W)
    with p.trace(m).open("rb") as ref, file.open("rb") as audit:
        for i in range(tr.TOTAL):
            ref.seek(i * stride + p.SITE * p.VEC.size)
            audit.seek(i * z.stride(m) + 16 * width(m))
            if ref.read(p.VEC.size) != audit.read(p.VEC.size):
                raise ValueError("Changed layer output")
            ref.seek((i + 1) * stride - tr.c.trace.REC.size)
            if ref.read(tr.c.trace.REC.size) != audit.read(tr.c.trace.REC.size):
                raise ValueError("Changed scores")


def isolated():
    z = tr.j.d.previous.isolate(bridge)
    z.ROOT = ROOT
    z.ORDER = p.FILES
    z.width = width
    z.N = tr.TOTAL
    z.DUP = DUP
    z.examples = examples
    z.deployment = tr.deployment
    z.config = config
    return z


@cache
def bridge_checks():
    return isolated()


@cache
def stage():
    z = isolated()
    z.validate = validate
    return z


def jobs():
    from campaign import Work

    yield Work(
        "factor-input-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (tr.c.trace.BUILD,),
    )
    for m in p.FILES:
        yield Work(
            "factor-input-" + m,
            stage().marker(m),
            (*tr.j.c.d.job().command[:-2], SCRIPT.name, m),
            (BUILD, p.a.READY, p.marker(m, p.PANELS[-1])),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            stage().run(sys.argv[1])
