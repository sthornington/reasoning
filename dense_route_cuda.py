"""Build a private CUDA backend variant. Leave the default library untouched."""

import json
import shlex
import subprocess
from pathlib import Path

import dense_route_expand as e
from binding_portable import checksum
from skills_probe import digest

p = e.p
SCRIPT = Path(__file__)
ROOT = e.ROOT / "runtime"
LIB = ROOT / "libggml-cuda.so.1"
CU = ROOT / "mm.cu"
DONE = ROOT / "built.json"
SOURCE = Path(".local/llama.cpp/ggml/src/ggml-cuda/mm.cu")
CMAKE = Path(".local/llama.cpp/build")
FOLDER = CMAKE / "ggml/src/ggml-cuda"
DIR = FOLDER / "CMakeFiles/ggml-cuda.dir"
TAGS = "ROUTE_FP32_MATRIX "


def source():
    text = SOURCE.read_text()
    names = ",".join(json.dumps(k) for k in sorted(e.SITES))
    before = "static bool ggml_cuda_mul_mat_cublas("
    helper = """#include <cstdio>
static bool route_precision_target(const ggml_tensor *w) {
    if (!ggml_is_quantized(w->type)) return false;
    static const char * const keys[]={NAMES};
    for (size_t k=0;k<sizeof(keys)/sizeof(*keys);++k) {
        if (!std::strcmp(keys[k],w->name)) return true;
    }
    return false;
}

""".replace("NAMES", names)
    changes = (
        (before, helper + before),
        (
            "    // if the GEMM writes another type than dst",
            """    if (route_precision_target(src0)) {
        compute_type=GGML_TYPE_F32;
        std::fprintf(stderr, "ROUTE_FP32_MATRIX %s\\n",src0->name);
    }
    // if the GEMM writes another type than dst""",
        ),
        (
            "    // tiny inner dimension",
            """    if (route_precision_target(src0)) {
        return ggml_cuda_mul_mat_cublas(ctx,src0,src1,dst);
    }
    // tiny inner dimension""",
        ),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("CUDA dispatch layout changed")
        text = text.replace(old, new)
    return text


def commands():
    db = json.loads((CMAKE / "compile_commands.json").read_text())
    (entry,) = [x for x in db if Path(x["file"]) == SOURCE.resolve()]
    args = shlex.split(entry["command"])
    obj = DIR / "mm.cu.o"
    target = str((ROOT / "mm.o").resolve())
    if (
        Path(entry["directory"]) != FOLDER.resolve()
        or args[-4:-2] != ["-c", str(SOURCE.resolve())]
        or args[-2] != "-o"
        or (FOLDER / args[-1]).resolve() != obj.resolve()
    ):
        raise ValueError("Unexpected compilation plan")
    compile_args = [
        *args[:-4],
        "-I" + str(SOURCE.parent.resolve()),
        "-c",
        str(CU.resolve()),
        "-o",
        target,
    ]
    link = shlex.split((DIR / "link.txt").read_text())
    objects = shlex.split((DIR / "objects1.rsp").read_text())
    old = str(obj.relative_to(FOLDER))
    ref = "@" + str((DIR / "objects1.rsp").relative_to(FOLDER))
    if link.count("-o") != 1 or objects.count(old) != 1 or link.count(ref) != 1:
        raise ValueError("Changed CUDA link plan")
    link[link.index("-o") + 1] = str(LIB.resolve())
    paths = [FOLDER / x for x in objects if x != old]
    objects[objects.index(old)] = target
    i = link.index(ref)
    return compile_args, [*link[:i], *objects, *link[i + 1 :]], paths


def config():
    compile_args, link, paths = commands()
    return {
        "driver": checksum(SCRIPT),
        "source": digest(source()),
        "cuda": checksum(SOURCE),
        "program": digest([compile_args, link]),
        "inputs": digest([checksum(x) for x in paths]),
        "base": checksum(CMAKE / "bin/libggml-cuda.so"),
        "sites": sorted(e.SITES),
    }


def checked(file=DONE):
    doc = p.c.load(file, config())
    if CU.read_text() != source() or doc != {"library": checksum(LIB)}:
        raise ValueError("Private CUDA variant changed")
    return doc


def build():
    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    compile_args, link, _ = commands()
    CU.write_text(source())
    for cmd in (compile_args, link):
        subprocess.run(cmd, cwd=FOLDER, check=True)
    p.c.save(DONE, cfg, {"library": checksum(LIB)}, checked)
    print("Verified private CUDA path", len(e.SITES), flush=True)


if __name__ == "__main__":
    build()
