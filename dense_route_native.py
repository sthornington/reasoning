"""Intervene on the actual rank-four coordinates during native inference."""

import os
import subprocess
import sys
from pathlib import Path

import dense_route_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, p, n, v = f.c, f.p, f.n, f.v
ROOT = f.ROOT / "native"
EXE, SRC, SEAL = ROOT / "route", ROOT / "route.cpp", ROOT / "seal.json"
PARENT, SELF, PATCH, RESET = "parent", "self", "transplant", "restore"
ARMS = (f.RAW, SELF, PATCH, *f.ARMS[1:], RESET)
TOKENS = {"YES": 57445, "NO": 14089, "FACT": 19267, "WEB": 1488}


def code():
    text = c.trace.source()

    def insert(key, val):
        nonlocal text
        if text.count(key) != 1:
            raise ValueError("Review target probe")
        text = text.replace(key, val)

    insert(
        "struct Capture {",
        """struct Capture {
    std::ifstream src;
    std::ofstream dest;
    int step=0,n=0;
    std::vector<float> features;
    const std::array<int,16> layers={SITES};""".replace(
            "SITES", ",".join(map(str, f.SITES))
        ),
    )
    insert(
        '    if (ask) return match || !std::strcmp(t->name, "result_norm");',
        """    bool projected=t->op==GGML_OP_MUL_MAT && t->ne[0]==4;
    if (ask) return match || projected || !std::strcmp(t->name, "result_norm");
    if (projected) {
        check(tap.step<16 && 2*tap.layers[tap.step]+1==s,"Unexpected projection site");
        int count=4*(tap.layers[tap.step]==25?1:tap.n);
        check(t->type==GGML_TYPE_F32 && ggml_nelements(t)==count && ggml_is_contiguous(t),"Unexpected projection shape");
        tap.features.resize(count);
        ggml_backend_tensor_get(t,tap.features.data(),0,count*sizeof(float));
        for (auto x:tap.features) check(std::isfinite(x),"Nonfinite projection");
        if (tap.dest.is_open()) {
            tap.dest.write(reinterpret_cast<const char *>(tap.features.data()),count*sizeof(float));
            check(bool(tap.dest),"Missing projection");
        }
        if (tap.src.is_open()) {
            tap.src.read(reinterpret_cast<char *>(tap.features.data()),count*sizeof(float));
            check(bool(tap.src),"Missing coordinate");
            ggml_backend_tensor_set(t,tap.features.data(),0,count*sizeof(float));
        }
        tap.step++;
        return true;
    }""",
    )
    insert("check(argc == 5,", "check(argc == 7,")
    insert(
        "    Capture state;",
        """    Capture state;
    if(std::strcmp(argv[5],"-")) {
        state.src.open(argv[5],std::ios::binary);check(bool(state.src),"Missing input");
    }
    if(std::strcmp(argv[6],"-")) {
        state.dest.open(argv[6],std::ios::binary|std::ios::trunc);check(bool(state.dest),"Missing output");
    }""",
    )
    insert("state.site = 0;", "state.site = 0; state.step=0; state.n=n;")
    insert(
        "auto *p = llama_get_logits_ith(ctx, -1);",
        'check(state.step==16,"Missing sites"); auto *p = llama_get_logits_ith(ctx, -1);',
    )
    insert(
        "    raw.close();",
        """    if (state.src.is_open()) check(state.src.peek()==EOF,"Extra features");
    if (state.dest.is_open()) {state.dest.close();check(bool(state.dest),"Output failed");}
    raw.close();""",
    )
    return text


def marker(k, arm):
    if (arm == PARENT and k != PARENT) or (
        arm != PARENT and (k not in f.LAYOUTS or arm not in ARMS)
    ):
        raise ValueError("Unknown deployment")
    return ROOT / (k + "-" + arm + ".json")


def paths(k, arm):
    marker(k, arm)
    if k == PARENT:
        return c.BASE, c.TOOL
    return p.paths(k)[0], f.path(k, f.RAW if arm in (SELF, PATCH, RESET) else arm)


def features(k):
    return marker(k, PARENT if k == PARENT else f.RAW).with_suffix(".features")


def setup():
    return {
        "source": checksum(Path(__file__)),
        "code": digest(code()),
        "sample": read(n.SEAL)["digest"],
        "labels": digest(labels()),
        "sites": list(f.SITES),
    }


def labels():
    expected = [TOKENS[q["gold"].split()[0]] for q in c.d.examples()[1][1]]
    if len(expected) != 64 or any(expected.count(x) != 16 for x in TOKENS.values()):
        raise ValueError("Unbalanced actions")
    return expected


def sealed(file=SEAL):
    info = c.load(file, setup())
    if SRC.read_text() != code() or checksum(EXE) != info["exe"]:
        raise ValueError("Unregistered probe")
    return info


def build():
    if SEAL.exists():
        return sealed()
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(SEAL, setup(), {"exe": checksum(EXE)}, sealed)


def config(k, arm):
    marker(k, arm)
    if k == PARENT:
        model, tool = n.identity(n.WIDE, n.WIDE)
    else:
        model = p.files()["files"][k]["model"]
        tool = f.records()["files"][
            f.key(k, f.RAW if arm in (SELF, PATCH, RESET) else arm)
        ]
    return {
        "model": model,
        "adapter": tool,
        "layout": k,
        "arm": arm,
        "seal": read(SEAL)["digest"],
        "features": read(marker(PARENT, PARENT) if arm == PATCH else marker(k, f.RAW))[
            "digest"
        ]
        if arm in (PATCH, SELF)
        else None,
    }


def checked(k, arm, file=None):
    dest = marker(k, arm)
    data = c.load(file or dest, config(k, arm))
    raw = dest.with_suffix(".bin")
    if raw.stat().st_size != n.N * n.STRIDE or checksum(raw) != data["states"]:
        raise ValueError("Invalid states")
    if arm in (PARENT, f.RAW) and checksum(features(k)) != data["features"]:
        raise ValueError("Invalid projections")
    if (
        arm in (SELF, RESET)
        and data["states"] != read(marker(k, f.RAW))["data"]["states"]
    ):
        raise ValueError("Rollback or self replay failed")
    return data


def run(k, arm):
    dest = marker(k, arm)
    if dest.exists():
        return checked(k, arm)
    cfg = config(k, arm)
    sealed()
    n.sealed()
    base, adapter = paths(k, arm)

    def verify():
        if (checksum(base), checksum(adapter)) != (cfg["model"], cfg["adapter"]):
            raise ValueError("Changed model")

    verify()
    src = "-"
    if arm in (PATCH, SELF):
        donor = PARENT if arm == PATCH else k
        checked(donor, PARENT if arm == PATCH else f.RAW)
        src = features(donor)
    out = features(k) if arm in (PARENT, f.RAW) else "-"
    ids = n.inputs()
    payload = (
        str(len(ids))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    raw = dest.with_suffix(".bin")
    tmp = dest.with_suffix(".partial")
    with log.open("wb") as fp:
        subprocess.run(
            [EXE, base, adapter, tmp, "4", src, out],
            input=payload,
            text=True,
            env=env,
            stderr=fp,
            check=True,
        )
    verify()
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != n.N * n.STRIDE
    ):
        raise ValueError("Missing replay")
    tmp.replace(raw)
    if out != "-" and out.stat().st_size != 16 * sum(15 * len(x) + 1 for x in ids):
        raise ValueError("Missing position")
    sha = checksum(raw)
    if arm == PARENT:
        if sha != n.checked(n.WIDE, n.WIDE)["states"]:
            raise ValueError("Parent differs from original run")
    elif arm not in (SELF, RESET):
        ref = n.marker(n.WIDE, n.WIDE) if arm == f.RAW else marker(k, f.RAW)
        with ref.with_suffix(".bin").open("rb") as a, raw.open("rb") as b:
            for j in range(n.N):
                a.seek(j * n.STRIDE)
                b.seek(j * n.STRIDE)
                if a.read(n.ROW) != b.read(n.ROW):
                    raise ValueError("Changed input before first adapter")
    c.save(
        dest,
        cfg,
        {"states": sha, "features": checksum(out) if out != "-" else None},
        lambda file: checked(k, arm, file),
    )
    print("Verified native adapter", k, arm, flush=True)


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_route_native.py")
    yield Work("route-prepare", SEAL, (*cmd, "build"), (n.SEAL,))
    prev = SEAL
    for k in (PARENT, *f.LAYOUTS):
        for arm in (PARENT,) if k == PARENT else ARMS:
            dest = marker(k, arm)
            deps = (prev,) if k == PARENT else (prev, f.DONE)
            yield Work("route-probe-" + k + "-" + arm, dest, (*cmd, k, arm), deps)
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
