"""Patch a measured donor residual at selected sequence positions after block 2."""

import os
import subprocess
from pathlib import Path

import dense_recover_early as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, p, v = e.c, e.p, e.v
ROOT = p.ROOT / "positions"
SRC, EXE, SEAL = ROOT / "switch.cpp", ROOT / "switch", ROOT / "seal.json"
WIDE, OFF, ON, FIRST, BODY, BEFORE, LAST, ALL, RESET = MODES = (
    "parent",
    "donor",
    "fitted",
    "first",
    "interior",
    "preceding",
    "last",
    "all",
    "reopen",
)
PATCH = (FIRST, BODY, BEFORE, LAST, ALL)
N = 480
STRIDE = c.trace.STRIDE
ROW = 3072 * 4
SITE = 5
MASK = 4


def code():
    text = c.trace.source()

    def insert(target, change):
        nonlocal text
        if text.count(target) != 1:
            raise ValueError("Recheck the original probe")
        text = text.replace(target, change)

    insert(
        "struct Capture {",
        """struct Capture {
    int n=0;
    std::string mode;
    std::vector<float> donor;
    std::ifstream in;
    std::ofstream out;""",
    )
    anchor = "        ggml_backend_tensor_get(t, tap.last[s].data(),"
    insert(
        anchor,
        """        if (s==5) {
            const int n=tap.n;
            check(n>2 && ggml_nelements(t)==n*dim,"Unexpected sequence extent");
            if (tap.mode=="donor") {
                tap.donor.resize(n*dim);
                ggml_backend_tensor_get(t,tap.donor.data(),0,n*dim*sizeof(float));
                tap.out.write(reinterpret_cast<const char *>(tap.donor.data()),n*dim*sizeof(float));
                check(bool(tap.out),"Missing donor write");
            } else if (tap.in.is_open()) {
                tap.donor.resize(n*dim);
                tap.in.read(reinterpret_cast<char *>(tap.donor.data()),n*dim*sizeof(float));
                check(bool(tap.in),"Missing donor block");
                int lo=0,hi=n;
                if (tap.mode=="first") hi=1;
                else if (tap.mode=="interior") {lo=1;hi=n-1;}
                else if (tap.mode=="preceding") hi=n-1;
                else if (tap.mode=="last") lo=n-1;
                else check(tap.mode=="all","Unexpected replacement");
                ggml_backend_tensor_set(t,tap.donor.data()+lo*dim,lo*dim*sizeof(float),(hi-lo)*dim*sizeof(float));
            }
        }
"""
        + anchor,
    )
    insert("check(argc == 5,", "check(argc == 7,")
    insert(
        "    Capture state;",
        """    Capture state;
    state.mode=argv[5];
    if (state.mode=="donor") {
        state.out.open(argv[6],std::ios::binary|std::ios::trunc);
        check(bool(state.out),"No donor destination");
    } else if (state.mode!="fitted" && state.mode!="parent" && state.mode!="reopen") {
        state.in.open(argv[6],std::ios::binary);
        check(bool(state.in),"No donor file");
    }""",
    )
    insert(
        "state.count = 0; state.site = 0;",
        "state.count = 0; state.site = 0; state.n=n;",
    )
    insert(
        "    raw.close();",
        """    if (state.in.is_open()) check(state.in.peek()==EOF,"Trailing donor data");
    if (state.out.is_open()) {state.out.close();check(bool(state.out),"Short donor output");}
    raw.close();""",
    )
    return text


def inputs():
    (qs, _, prompts), _, _ = v.h.dataset()
    new = [prompts[v.h.live.DIRECT, q.prompt] for q in qs]
    old = c.d.inputs()
    if (
        len(new) != 224
        or len(set(map(tuple, old + new))) != 992
        or any(not 4 < len(x) <= 512 for x in new)
    ):
        raise ValueError("Unpaired prompts")
    return old[512:] + new


def marker(k, mode):
    if mode not in MODES or (k != WIDE if mode == WIDE else k not in e.LAYOUTS):
        raise ValueError("Unknown arm")
    return ROOT / (k + "-" + mode + ".json")


def donor(k):
    return ROOT / (k + "-states.bin")


def spec():
    return {
        "source": checksum(Path(__file__)),
        "native": digest(code()),
        "inputs": digest(inputs()),
        "study": read(e.DONE)["digest"],
        "parent": c.setup(),
    }


def sealed(file=SEAL):
    info = c.load(file, spec())
    if SRC.read_text() != code() or checksum(EXE) != info["exe"]:
        raise ValueError("Unregistered probe")
    return info


def build():
    if SEAL.exists():
        return sealed()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(SEAL, cfg, {"exe": checksum(EXE)}, sealed)
    print("Verified two position panels", N, flush=True)


def paths(k, mode):
    marker(k, mode)
    if k == WIDE:
        return c.BASE, c.TOOL
    return p.paths(k)[0], e.path(k, MASK if mode == OFF else 0)


def identity(k, mode):
    if k == WIDE:
        cfg = c.setup()["reference"]
        return cfg["model"], cfg["adapter"]
    return p.files()["files"][k]["model"], e.files()[
        e.code(k, MASK if mode == OFF else 0)
    ]


def config(k, mode):
    return {
        "model": list(identity(k, mode)),
        "layout": k,
        "mode": mode,
        "seal": read(SEAL)["digest"],
        "source": read(marker(k, OFF))["digest"] if mode in PATCH else None,
    }


def checked(k, mode, file=None):
    dest = marker(k, mode)
    data = c.load(file or dest, config(k, mode))
    raw = dest.with_suffix(".bin")
    if raw.stat().st_size != N * STRIDE or checksum(raw) != data["states"]:
        raise ValueError("Trace mismatch")
    if mode == OFF and checksum(donor(k)) != data["donor"]:
        raise ValueError("Donor drift")
    return data


def compare(k, mode, raw):
    if mode in (WIDE, ON, OFF):
        ref = (
            c.BINARY
            if mode == WIDE
            else (
                v.marker(k, v.TRACE) if mode == ON else e.marker(k, MASK)
            ).with_suffix(".bin")
        )
        if mode == WIDE:
            c.checked()
        elif mode == ON:
            v.traced(k)
        elif checksum(ref) != e.measured(k, MASK)["binary"]:
            raise ValueError("Wrong independent donor")
        with raw.open("rb") as a, ref.open("rb") as b:
            if mode == WIDE:
                b.seek(512 * STRIDE)
            for _ in range(256):
                if a.read(STRIDE) != b.read(STRIDE):
                    raise ValueError("Earlier replay failed")
        if mode != ON:
            return
    if mode in (RESET, ALL):
        if checksum(raw) != checked(k, OFF if mode == ALL else ON)["states"]:
            raise ValueError("Failed exact replacement or rollback")
        return
    off = marker(k, OFF).with_suffix(".bin")
    on = marker(k, ON).with_suffix(".bin")
    with off.open("rb") as a, on.open("rb") as b, raw.open("rb") as fp:
        for _ in range(N):
            d, r, x = a.read(STRIDE), b.read(STRIDE), fp.read(STRIDE)
            if x[: SITE * ROW] != d[: SITE * ROW] or x[: SITE * ROW] != r[: SITE * ROW]:
                raise ValueError("Unexpected earlier change")
            ref = d if mode == LAST else r
            if x[SITE * ROW : (SITE + 1) * ROW] != ref[SITE * ROW : (SITE + 1) * ROW]:
                raise ValueError("Unexpected last position")


def run(k, mode):
    dest = marker(k, mode)
    if dest.exists():
        return checked(k, mode)
    sealed()
    cfg = config(k, mode)
    base, adapter = paths(k, mode)
    if (checksum(base), checksum(adapter)) != identity(k, mode):
        raise ValueError("Changed deployment")
    if mode in PATCH:
        checked(k, OFF)
    ids = inputs()
    payload = (
        str(N) + "\n" + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    raw = dest.with_suffix(".bin")
    tmp = dest.with_suffix(".partial")
    with log.open("wb") as f:
        subprocess.run(
            [EXE, base, adapter, tmp, "4", mode, donor(k)],
            input=payload,
            text=True,
            env=env,
            stderr=f,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != N * STRIDE
        or (checksum(base), checksum(adapter)) != identity(k, mode)
    ):
        raise ValueError("Incomplete replay")
    tmp.replace(raw)
    if mode == OFF and donor(k).stat().st_size != sum(map(len, ids)) * ROW:
        raise ValueError("Unmatched donor size")
    compare(k, mode, raw)
    data = {
        "states": checksum(raw),
        "donor": checksum(donor(k)) if mode == OFF else None,
    }
    c.save(dest, cfg, data, lambda file: checked(k, mode, file))
    print("Verified position intervention", k, mode, N, flush=True)


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_position_native.py")
    yield Work("positions-prepare", SEAL, (*cmd, "build"), (e.DONE, v.h.INPUTS))
    prev = SEAL
    for k in (WIDE, *e.LAYOUTS):
        for mode in (WIDE,) if k == WIDE else MODES[1:]:
            dest = marker(k, mode)
            needs = (prev,) if k == WIDE else (prev, e.marker(k, MASK))
            yield Work("positions-" + k + "-" + mode, dest, (*cmd, k, mode), needs)
            prev = dest


if __name__ == "__main__":
    import sys

    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
