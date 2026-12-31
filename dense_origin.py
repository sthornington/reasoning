"""Replicate the first-token finding on fresh histories and isolate single physical rows."""

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import dense_layer_two as site
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, c, n = site.d, site.c, site.n
ROOT = site.ROOT / "origin"
INPUTS, SRC, EXE, BUILD = (
    ROOT / x for x in ("inputs.json", "observe.cpp", "measure", "built.json")
)
SEEDS = (1912317, 1912343, 1912377)
BASE, RESET = "wide", "restore"
GATE = "row"
CASES = {
    BASE: ((), -1),
    GATE: ((0,), -1),
    "twin": ((8352,), -1),
    "together": ((0, 8352), -1),
    "near": ((2,), -1),
    "rest": (tuple(range(1, 256)), -1),
    "whole": (tuple(range(256)), -1),
    "activation": ((), 0),
    "first": ((), 1),
    "after": ((), 2),
    RESET: ((), -1),
}


def pairs():
    seen = {q[0] for *_, pair in d.pairs() for q in pair}
    seen.update(q[0] for rows, _ in d.lesson.lessons() for q in rows)
    seen.update(
        q[0] for state in (True, False) for pair in d.lesson.probe(state) for q in pair
    )
    seen.update(q.prompt for q in d.lesson.live.fresh())
    count = 0
    for seed in SEEDS:
        for level in d.LEVELS:
            cases = d.lesson.cases(seed + level, level)
            if len(cases) != 128:
                raise ValueError("Unexpected draw")
            for i, pair in enumerate(cases):
                if i % 32 >= 12:
                    continue
                keys = {q[0] for q in pair}
                if len(keys) != 2 or keys & seen or pair[0][-1] == pair[1][-1]:
                    raise ValueError("Repeated history")
                seen.update(keys)
                count += 2
                yield seed, level, d.lesson.KINDS[i // 32], pair
    if count != d.N:
        raise ValueError("Incomplete panel")


def input_config():
    return {
        "driver": checksum(Path(__file__)),
        "source": d.config(),
        "prior": read(d.INPUTS)["digest"],
        "new": digest(list(pairs())),
    }


def inputs(file=None):
    values = c.load(file or INPUTS, input_config())
    histories = {tuple(v) for v, _ in values}
    old = {tuple(v) for v, _ in d.checked()}
    old.update(map(tuple, d.tr.a.c.d.inputs()))
    if len(values) != d.N or len(histories) != d.N or histories & old:
        raise ValueError("Overlapping histories")
    for row, target in values:
        if (
            row[0] != 1
            or not 4 < len(row) <= 512
            or any(type(x) is not int or not 0 <= x < 131072 for x in (*row, target))
        ):
            raise ValueError("Invalid tokens")
    return values


def prepare():
    if INPUTS.exists():
        return inputs()
    from transformers import AutoTokenizer

    source = d.tr.a.c.d.prior.live
    tok = AutoTokenizer.from_pretrained(
        source.LAB / source.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    questions = [q for *_, pair in pairs() for q in pair]
    out = []
    for prefix, work, _ in d.lesson.encode(tok, questions):
        j = len(work) // 2
        out.append([prefix + work[:j], work[j]])
    ROOT.mkdir(parents=True, exist_ok=True)
    c.save(INPUTS, input_config(), out, inputs)
    print("Verified independent histories", len(out), flush=True)


def code():
    source = n.code()

    def sub(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Changed probe")
        source = source.replace(old, new)

    sub("groups<33", "groups<=256")
    sub("last_group<32", "last_group<3 && (!groups || last_group<0)")
    sub("row<33 && row!=last_group", "row<8448")
    sub("expected.data()+row*bytes,bytes,0", "expected.data()+row*1320,1320,0")
    sub("static int last_group=-1;", "static int last_group=-1, expected_length=0;")
    sub("        state.count = 0;", "        expected_length=n; state.count = 0;")
    start = source.index("            float zero[256]")
    end = source.index("        for(int i=0;i<8448;++i) check", start)
    return (
        source[:start]
        + """
            check(ggml_nelements(t)==expected_length*8448,"Short history");
            std::vector<float> full(ggml_nelements(t)), actual(full.size());
            size_t size=full.size()*sizeof(float);
            ggml_backend_tensor_get(t,full.data(),0,size);
            for(int p=0;p<expected_length;++p) {
                if(last_group==0 || (last_group==1 && p==0) ||
                   (last_group==2 && p>0)) full[p*8448]=0;
            }
            ggml_backend_tensor_set(t,full.data(),0,size);
            ggml_backend_tensor_get(t,actual.data(),0,size);
            check(!std::memcmp(actual.data(),full.data(),size),"Wrong channel");
        }
"""
        + source[end:]
    )


def spec():
    return {
        "native": n.spec(),
        "code": digest(code()),
        "inputs": read(INPUTS)["digest"],
        "driver": checksum(Path(__file__)),
    }


def built(file=None):
    doc = c.load(file or BUILD, spec())
    if SRC.read_text() != code() or doc != {"exe": checksum(EXE)}:
        raise ValueError("Changed probe")
    return doc


def build():
    if BUILD.exists():
        return built()
    inputs()
    SRC.write_text(code())
    d.tr.a.c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(arm):
    if arm not in CASES:
        raise ValueError("Invalid manipulation")
    return ROOT / (arm + ".json")


def cfg(arm):
    rows, mode = CASES[arm]
    return {
        "build": built(),
        "spec": spec(),
        "arm": arm,
        "rows": list(rows),
        "mode": mode,
        "model": d.tr.s.files(d.tr.s.WIDE)[1],
    }


def checked(arm, file=None):
    doc = c.load(file or marker(arm), cfg(arm))
    if len(doc["top"]) != d.N or any(
        type(x) is not int or not 0 <= x < 131072 for x in doc["top"]
    ):
        raise ValueError("Incomplete result")
    if checksum(marker(BASE).with_suffix(".bin")) != doc["parent"]:
        raise ValueError("Different activations")
    if arm == RESET and doc != checked(BASE):
        raise ValueError("Restore failed")
    if arm == "activation" and doc["top"] != checked(GATE)["top"]:
        raise ValueError("Gate and activation disagree")
    return doc


def verify_row(original, current, mask):
    if len(original) != n.STRIDE or len(current) != n.STRIDE:
        raise ValueError("Short activation")
    if not mask:
        if current != original:
            raise ValueError("State changed")
        return
    expected = bytearray(original)
    for idx in mask:
        v = struct.unpack_from("<f", current, 4 * idx)[0]
        if v != 0 or not math.isfinite(v):
            raise ValueError("Mask left an active coordinate")
        struct.pack_into("<f", expected, 4 * idx, v)
    if current != expected:
        raise ValueError("Unrelated activation changed")


def run(arm):
    dest = marker(arm)
    if dest.is_file():
        return checked(arm)
    info = cfg(arm)
    panel = inputs()
    paths = d.tr.s.verify(d.tr.s.WIDE)
    ids = [r for r, _ in panel]
    ids.extend(ids[::48])
    mask, mode = CASES[arm]
    payload = (
        " ".join(map(str, [len(mask), mode, *mask, len(ids)]))
        + "\n"
        + "".join(" ".join(map(str, [len(r), *r])) + "\n" for r in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(d.tr.a.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    log = dest.with_suffix(".log")
    raw = dest.with_suffix(".raw")
    with log.open("wb") as err:
        subprocess.run(
            [EXE, *paths, raw, "4"],
            input=payload,
            text=True,
            stderr=err,
            env=env,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or paths != d.tr.s.verify(d.tr.s.WIDE)
    ):
        raise ValueError("Changed weights")
    tmp = dest.with_suffix(".partial")
    with raw.open("rb") as src, tmp.open("wb") as output:
        top = n.split(src, output, [], None)
    reference = marker(BASE).with_suffix(".bin")
    if arm == BASE:
        tmp.replace(reference)
    else:
        checked(BASE)
        with reference.open("rb") as old, tmp.open("rb") as new:
            for _ in panel:
                verify_row(old.read(n.STRIDE), new.read(n.STRIDE), mask)
        tmp.unlink()
    data = {"top": top, "parent": checksum(reference)}
    c.save(dest, info, data, lambda file: checked(arm, file))
    raw.unlink()
    print(
        "Verified",
        arm,
        sum(t == y for t, (_, y) in zip(top, panel, strict=True)),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "origin-inputs", INPUTS, ("./run-block-cut", "--origin-inputs"), (d.INPUTS,)
    )
    yield Work(
        "origin-build",
        BUILD,
        ("python3", "dense_origin.py", "build"),
        (INPUTS, n.BUILD),
    )
    for arm in CASES:
        deps = [BUILD, site.marker("first"), site.marker("after")]
        if arm != BASE:
            deps.append(marker(BASE))
        if arm == "activation":
            deps.append(marker(GATE))
        if arm == RESET:
            deps.extend(marker(key) for key in CASES if key not in (BASE, RESET))
        yield Work(
            "origin-" + arm,
            marker(arm),
            (*d.tr.a.c.d.job().command[:-2], "dense_origin.py", arm),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            prepare()
        elif sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
