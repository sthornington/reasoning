"""Cross native feed-forward weights and their actual inputs at every depth."""

import os
import subprocess
import sys
from pathlib import Path

import dense_tile_trace as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, b = d.c, d.b
ROOT = d.ROOT / "inputs"
SRC = ROOT / "feed.cpp"
EXE = ROOT / "feed"
READY = ROOT / "build.json"
SMALL = (b.BASE, *b.m.ARMS)
ARMS = {
    k + "-" + name: pair
    for k in SMALL
    for name, pair in (("weights", (k, d.WIDE)), ("states", (d.WIDE, k)))
}
STRIDE = c.trace.STRIDE
VECTOR = c.trace.f.VECTOR.size


def code():
    text = c.d.code()
    edits = [
        (
            "struct Capture {",
            """struct Capture {
    bool inject=false;
    std::array<std::array<float,dim>,52> donor;""",
        ),
        (
            "        ggml_backend_tensor_get(t, tap.last[s].data(),",
            """
        const size_t off=(ggml_nelements(t)-dim)*sizeof(float);
        if (tap.inject && s%2==0) {
            ggml_backend_tensor_set(t,tap.donor[s].data(),off,dim*sizeof(float));
        }
        ggml_backend_tensor_get(t, tap.last[s].data(),""",
        ),
        (
            "        tap.site++;",
            """
        if (tap.inject && s%2==0) check(!std::memcmp(tap.last[s].data(),
            tap.donor[s].data(),dim*sizeof(float)), "Failed activation write");
        for (float a:tap.last[s]) check(std::isfinite(a), "Nonfinite residual");
        tap.site++;""",
        ),
        (
            "    Capture state;",
            """    Capture state;
    std::ifstream donor(argv[2],std::ios::binary);
    check(bool(donor),"Missing source");""",
        ),
        (
            "        state.count = 0;",
            f"""
        check(count==264, "Wrong number of runs");
        state.inject=j<260;
        if (state.inject) {{
            int index=j<256 ? j : (j-256)*64;
            donor.seekg(static_cast<std::streamoff>(index)*{STRIDE});
            check(bool(donor.read(reinterpret_cast<char*>(state.donor.data()),
                sizeof(state.donor))), "Short source");
        }}
        state.count = 0;""",
        ),
    ]
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError("Changed observer")
        text = text.replace(old, new)
    return text


def setup():
    return {
        "program": checksum(Path(__file__)),
        "source": digest(code()),
        "base": d.config(d.WIDE),
        "traces": {k: read(d.marker(k))["digest"] for k in (d.WIDE, *SMALL, d.t.RESET)},
    }


def built(path=READY):
    doc = c.load(path, setup())
    if code() != SRC.read_text() or checksum(EXE) != doc["exe"]:
        raise ValueError("Native intervention changed")
    return doc


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = setup()
    SRC.write_text(code())
    c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(READY, cfg, {"exe": checksum(EXE)}, built)


def marker(key):
    if key not in ARMS:
        raise ValueError("Unknown recipient")
    return ROOT / (key + ".json")


def config(key):
    marker(key)
    recipient, donor = ARMS[key]
    return {
        "build": built(),
        "setup": setup(),
        "recipient": d.config(recipient),
        "donor": d.config(donor),
    }


def checked(key, file=None):
    dest = marker(key)
    doc = c.load(file or dest, config(key))
    raw = dest.with_suffix(".bin")
    if (
        raw.stat().st_size != 256 * STRIDE
        or checksum(raw) != doc["sha256"]
        or not 256 <= doc["equal"] <= 256 * 26
    ):
        raise ValueError("Changed activations")
    return doc


def verify_row(patch, source, original):
    if any(len(x) != STRIDE for x in (patch, source, original)):
        raise ValueError("Short residual row")
    equal = 0
    for site in range(0, 52, 2):
        off = site * VECTOR
        a = slice(off, off + VECTOR)
        out = slice(off + VECTOR, off + 2 * VECTOR)
        if patch[a] != source[a]:
            raise ValueError("Did not use donor input")
        if source[a] == original[a]:
            equal += 1
            if patch[out] != original[out]:
                raise ValueError("Same input gave different output")
        elif not site:
            raise ValueError("Different computation before first feed-forward branch")
    return equal


def verify(tmp, donor, start):
    if tmp.stat().st_size != 264 * STRIDE:
        raise ValueError("Wrong payload size")
    with tmp.open("r+b") as dst, donor.open("rb") as src, start.open("rb") as old:
        count = sum(
            verify_row(dst.read(STRIDE), src.read(STRIDE), old.read(STRIDE))
            for _ in range(256)
        )
        for i in range(4):
            row = 64 * i * STRIDE
            dst.seek(row)
            prior = dst.read(STRIDE)
            dst.seek((256 + i) * STRIDE)
            if dst.read(STRIDE) != prior:
                raise ValueError("Patch failed repeat")
            old.seek(row)
            dst.seek((260 + i) * STRIDE)
            if dst.read(STRIDE) != old.read(STRIDE):
                raise ValueError("Rollback changed original states")
        dst.truncate(256 * STRIDE)
    return count


def run(key):
    dest = marker(key)
    if dest.exists():
        return checked(key)
    cfg = config(key)
    recipient, donor = ARMS[key]
    d.checked(donor)
    d.checked(recipient)
    model = d.model(recipient)
    source = d.marker(donor).with_suffix(".bin")
    original = d.marker(recipient).with_suffix(".bin")
    ids = c.d.inputs()[512:]
    rows = ids + ids[::64] + ids[::64]
    payload = (
        str(len(rows))
        + "\n"
        + "".join(" ".join(map(str, [len(x), *x])) + "\n" for x in rows)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(c.trace.v.layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    tmp = dest.with_suffix(".partial")
    log = dest.with_suffix(".log")
    if checksum(model) != cfg["recipient"]["model"]:
        raise ValueError("Wrong model")
    with log.open("wb") as err:
        subprocess.run(
            [EXE, model, source, tmp, "4"],
            env=env,
            stderr=err,
            input=payload,
            text=True,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or checksum(model) != cfg["recipient"]["model"]
    ):
        raise ValueError("Deployment changed")
    count = verify(tmp, source, original)
    tmp.replace(dest.with_suffix(".bin"))
    data = {"sha256": checksum(dest.with_suffix(".bin")), "equal": count}
    c.save(dest, cfg, data, lambda p: checked(key, p))
    print(
        "Verified",
        key,
        count,
        "identity cases, four repeats and four rollbacks",
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*c.d.job().command[:-2], "dense_tile_input.py")
    yield Work("tiles-input-build", READY, (*cmd, "build"), (d.marker(d.t.RESET),))
    for k in SMALL:
        yield Work(
            "tiles-input-" + k + "-weights",
            marker(k + "-weights"),
            (*cmd, k + "-weights"),
            (READY,),
        )
        yield Work(
            "tiles-input-" + k + "-states",
            marker(k + "-states"),
            (*cmd, k + "-states"),
            (READY, marker(k + "-weights")),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(*sys.argv[1:])
