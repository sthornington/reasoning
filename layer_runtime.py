"""Isolate a per-layer Mistral FFN loader in a private directory beside llama.cpp."""

import os
import shlex
import subprocess
from pathlib import Path

from binding_portable import BINS, checksum
from inquiry import write
from width_study import read

TREE = BINS.resolve().parents[1]
DEST = TREE.parent / "per-layer"
LIB = DEST / "libllama.so.1"
SERVER = DEST / "llama-server"
DONE = DEST / "compiled.json"
MODEL = TREE / "src/models/mistral3.cpp"


def per_layer(text):
    loop = "for (int i = 0; i < n_layer; ++i) {\n        auto & layer = layers[i];"
    if text.count(loop) != 1 or "hparams.n_ff(i)" in text:
        raise ValueError("Recheck the local Mistral loader")
    return text.replace(loop, loop + "\n        const int64_t n_ff = hparams.n_ff(i);")


def identity():
    return {
        "version": 1,
        "stock": checksum(BINS / "libllama.so.1"),
        "server": checksum(BINS / "llama-server"),
        "source": checksum(MODEL),
        "patch": checksum(Path(__file__)),
    }


def build():
    DEST.mkdir(exist_ok=True)
    cfg = identity()
    work = TREE / "build/src"
    obj = work / "CMakeFiles/llama.dir"
    files = [
        file for file in (obj / "Unity").glob("*.cxx") if str(MODEL) in file.read_text()
    ]
    (unit,) = files
    flags = []
    for line in (obj / "flags.make").read_text().splitlines():
        if line.startswith(("CXX_FLAGS =", "CXX_DEFINES =", "CXX_INCLUDES =")):
            flags.extend(shlex.split(line.split("=", 1)[1]))
    link = shlex.split((obj / "link.txt").read_text())
    patch = DEST / "mistral3.cpp"
    patch.write_text(per_layer(MODEL.read_text()))
    source = DEST / "models.cxx"
    source.write_text(unit.read_text().replace(str(MODEL), str(patch)))
    target = DEST / "models.o"
    subprocess.run(
        [
            link[0],
            *flags,
            "-I" + str(MODEL.parent),
            "-c",
            str(source),
            "-o",
            str(target),
        ],
        check=True,
        cwd=work,
    )
    link[link.index(str(unit.relative_to(work)) + ".o")] = str(target)
    lib = LIB.with_suffix(".partial")
    link[link.index("-o") + 1] = str(lib)
    subprocess.run(link, check=True, cwd=work)
    lib.replace(LIB)
    binary = (BINS / "llama-server").resolve()
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(DEST)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
    }
    libraries = subprocess.check_output(["ldd", str(binary)], env=env, text=True)
    if (
        "libllama.so.1 => " + str(LIB) + " " not in libraries
        or "not found" in libraries
    ):
        raise ValueError("Private library not resolved")
    SERVER.write_text(
        "#!/bin/sh\nexport LD_LIBRARY_PATH="
        + shlex.quote(str(DEST))
        + ':"${LD_LIBRARY_PATH:-}"\nexec '
        + shlex.quote(str(binary))
        + ' "$@"\n'
    )
    SERVER.chmod(0o755)
    subprocess.run([str(SERVER), "--version"], check=True)
    if identity() != cfg:
        raise ValueError("Changed stock runtime")
    write(DONE, {"config": cfg, "library": checksum(LIB), "wrapper": checksum(SERVER)})


def checked():
    rec = read(DONE)
    if rec != {
        "config": identity(),
        "library": checksum(LIB),
        "wrapper": checksum(SERVER),
    }:
        raise ValueError("Changed per-layer runtime")
    return rec


if __name__ == "__main__":
    if not DONE.exists() or read(DONE)["config"] != identity():
        build()
    checked()
