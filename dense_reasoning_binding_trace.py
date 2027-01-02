"""Capture the last normalized input before either gated projection in native GGUF."""

import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_reasoning_binding as d
import rule_timed
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
k, t, c, b = d.k, d.t, d.c, d.b
ROOT = d.ROOT / "gates"
SRC, EXE = ROOT / "capture.cpp", ROOT / "capture"
DATA, DONE = ROOT / "input.bin", ROOT / "record.json"
N = t.N + c.t.STEPS


def source():
    raw = c.t.source()
    start = raw.index("    bool input=tap.hits==0;")
    raw = (
        raw[:start]
        + """
    if (std::strcmp(t->name,"ffn_norm-25")==0) {
        if (ask) return true;
        verify(tap.hits==0 && !tap.got && t->type==GGML_TYPE_F32 &&
             ggml_is_contiguous(t) && ggml_nelements(t)==Hidden &&
             t->ne[0]==Hidden,"Bad gate input");
        ggml_backend_tensor_get(t,tap.before.data(),0,sizeof(State));
        for (float x:tap.before) verify(std::isfinite(x),"Invalid normalized state");
        tap.got=true;
        return true;
    }
"""
        + raw[start:]
    )
    changes = [
        ("    State h;", "    State h, before;\n    bool got=false;"),
        ("tap.hits=0;", "tap.hits=0; tap.got=false;"),
        ("tap.hits==2,", "tap.hits==2 && tap.got,"),
        ("row<744", f"row<{N}"),
        ("auto v=tap.x;", "auto v=tap.x; auto before=tap.before;"),
        ("v==tap.x,", "v==tap.x && before==tap.before,"),
        (
            "        verify(bool(out),",
            """        out.write(reinterpret_cast<const char *>(before.data()),sizeof(before));
        verify(bool(out),""",
        ),
    ]
    for original, replacement in changes:
        if raw.count(original) != 1:
            raise ValueError("Unexpected native probe")
        raw = raw.replace(original, replacement)
    return raw


def sequences():
    return [v for v, _ in t.requests()] + c.t.ids_checked()


@cache
def config():
    d.checked()
    c.checked()
    return {
        "script": checksum(SCRIPT),
        "folds": read(d.DONE)["digest"],
        "extras": read(c.DONE)["digest"],
        "model": k.g.model_id(k.PARENT),
        "ids": b.digest(sequences()),
        "steps": N,
    }


def checked(file=None):
    result = b.ref.STORE.load(file or DONE, config())
    if (
        SRC.read_text() != source()
        or DATA.stat().st_size != 4 * k.p.W * N
        or result != {"capture": checksum(DATA), "program": checksum(EXE)}
    ):
        raise ValueError("Different gate inputs")
    return result


def extract(path):
    stride = 4 * k.r.WIDTH
    if path.stat().st_size != 4 * (k.r.WIDTH + k.p.W) * N:
        raise ValueError("Truncated gate capture")
    tmp = DATA.with_suffix(".partial")
    with path.open("rb") as raw, tmp.open("wb") as out:
        for ref, count in ((t.DATA, t.N), (c.DATA, c.t.STEPS)):
            with ref.open("rb") as original:
                for _ in range(count):
                    if raw.read(stride) != original.read(4 * c.width())[:stride]:
                        raise ValueError("Upstream gate observation changed the output")
                    out.write(raw.read(k.p.W * 4))
    tmp.replace(DATA)


def collect():
    if DONE.exists():
        return checked()
    cfg = config()
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    prompts = "".join(" ".join(map(str, [len(s), *s])) + "\n" for s in sequences())
    with TemporaryDirectory(dir="/dev/shm") as work:
        out = Path(work) / "raw"
        with k.m.runtime().temporary_model(k.PARENT) as (model, sha):
            if sha != cfg["model"]:
                raise ValueError("Different parent")
            subprocess.run([EXE, model, out], input=prompts, check=True, text=True)
        extract(out)
    b.ref.STORE.save(
        DONE, cfg, {"capture": checksum(DATA), "program": checksum(EXE)}, checked
    )
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-binding-gates",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name),
        (d.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        collect()
        print("Verified upstream and downstream replay", N)
