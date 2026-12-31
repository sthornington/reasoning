"""Compare final-position interventions with matched physical gate ablations."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import dense_budget_cases as d
from binding_portable import checksum
from skills_probe import digest
from width_study import read

native, c = d.tr.a.native, d.c
ROOT = d.ROOT
SRC, EXE, BUILD = ROOT / "causal.cpp", ROOT / "causal", ROOT / "build.json"
WIDTH = d.plan.p.FULL
STRIDE = 4 * WIDTH
BLOCK = 4 * d.plan.p.BLOCK
COUNT = d.N // 48


def code():
    text = native.code()

    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed measurement")
        text = text.replace(old, new)

    replace(
        '#include "llama.h"',
        '#include "llama.h"\n#include "llama-model.h"\nstatic int last_group=-1;',
    )
    replace(
        "        for(int i=0;i<8448;++i) check",
        """        if(tap.observed==3 && last_group>=0) {
            float zero[256]={}, actual[256];
            size_t where=(ggml_nelements(t)-8448+256*last_group)*sizeof(float);
            ggml_backend_tensor_set(t,zero,where,sizeof(zero));
            ggml_backend_tensor_get(t,actual,where,sizeof(actual));
            check(!std::memcmp(actual,zero,sizeof(zero)),"Transient write failed");
        }
        for(int i=0;i<8448;++i) check""",
    )
    replace(
        "    auto cp = llama_context_default_params();",
        """    constexpr size_t bytes=256*1320;
    int groups;
    check(bool(std::cin>>groups>>last_group) && groups>=0 && groups<33 &&
          last_group>=-1 && last_group<32,"Bad manipulation");
    auto *gate=const_cast<ggml_tensor*>(model->get_tensor("blk.2.ffn_gate.weight"));
    check(gate && gate->type==GGML_TYPE_Q3_K && gate->ne[0]==3072 && gate->ne[1]==8448 &&
          gate->nb[1]==1320 && ggml_nbytes(gate)==33*bytes && ggml_is_contiguous(gate) &&
          gate->buffer && !ggml_backend_buffer_is_host(gate->buffer),"Gate format");
    std::vector<unsigned char> original(33*bytes), changed(33*bytes), expected(33*bytes);
    ggml_backend_tensor_get(gate,original.data(),0,original.size());
    expected=original;
    int prev=-1;
    for(int g=0;g<groups;++g) {
        int row;
        check(bool(std::cin>>row) && row>prev && row<33 && row!=last_group,"Bad gate group");
        std::fill_n(expected.data()+row*bytes,bytes,0);
        prev=row;
    }
    if(groups) ggml_backend_tensor_set(gate,expected.data(),0,expected.size());
    ggml_backend_tensor_get(gate,changed.data(),0,changed.size());
    check(changed==expected,"Gate mutation");
    auto cp = llama_context_default_params();""",
    )
    replace("if (k != yes && k != no && p[k] > p[best])", "if (p[k] > p[best])")
    start = text.index(
        "        raw.write(reinterpret_cast<const char *>(state.hidden.data())"
    )
    end = text.index("        check(bool(raw)", start)
    text = (
        text[:start]
        + """        raw.write(reinterpret_cast<const char *>(state.hidden.data()+2*8448),8448*sizeof(float));
        raw.write(reinterpret_cast<const char *>(&best),sizeof(best));
"""
        + text[end:]
    )
    replace(
        "    llama_batch_ext_free(batch);",
        """    llama_synchronize(ctx);
    ggml_backend_tensor_set(gate,original.data(),0,original.size());
    ggml_backend_tensor_get(gate,changed.data(),0,changed.size());
    check(changed==original,"Gate did not restore");
    llama_batch_ext_free(batch);""",
    )
    return text


def spec():
    return {
        "driver": checksum(Path(__file__)),
        "source": digest(code()),
        "panel": read(d.INPUTS)["digest"],
        "runtime": d.tr.s.runtime(),
    }


def built(file=None):
    value = c.load(file or BUILD, spec())
    if SRC.read_text() != code() or checksum(EXE) != value["exe"]:
        raise ValueError("Changed probe")
    return value


def build():
    if BUILD.exists():
        return built()
    d.checked()
    SRC.write_text(code())
    d.tr.a.c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(arm):
    if arm not in d.ARMS:
        raise ValueError("Unknown control")
    return ROOT / (arm + ".json")


def cfg(arm):
    groups, extra = d.conditions()[arm]
    return {
        "build": built(),
        "setup": spec(),
        "arm": arm,
        "rows": groups,
        "last": extra,
        "parent": d.tr.s.files(d.tr.s.WIDE)[1],
    }


def split(raw, dst, groups, base):
    scores = []
    repeats = []
    for i in range(d.N):
        row = raw.read(STRIDE + 4)
        if len(row) != STRIDE + 4:
            raise ValueError("Incomplete observation")
        if i % 48 == 0:
            repeats.append(row)
        if base is not None:
            original = base.read(STRIDE)
            for j in range(33):
                start = j * BLOCK
                chunk = row[start : start + BLOCK]
                if j in groups:
                    if any(x != 0 for x in memoryview(chunk).cast("f")):
                        raise ValueError("Gate remained active")
                elif chunk != original[start : start + BLOCK]:
                    raise ValueError("Other channels changed")
        dst.write(row[:STRIDE])
        scores.append(struct.unpack_from("<i", row, STRIDE)[0])
    if (
        len(repeats) != COUNT
        or any(row != raw.read(len(row)) for row in repeats)
        or raw.read(1)
    ):
        raise ValueError("Native replay mismatch")
    return scores


def checked(arm, file=None):
    data = c.load(file or marker(arm), cfg(arm))
    path = marker(arm).with_suffix(".bin")
    if (
        len(data["top"]) != d.N
        or any(type(v) is not int or not 0 <= v < 131072 for v in data["top"])
        or path.stat().st_size != STRIDE * d.N
        or checksum(path) != data["sha"]
    ):
        raise ValueError("Invalid next token probe")
    if arm == d.RESTORE and data != checked(d.FULL):
        raise ValueError("Different answers on reopening")
    return data


def run(arm):
    from contextlib import nullcontext

    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    config = cfg(arm)
    inputs = d.checked()
    paths = d.tr.s.verify(d.tr.s.WIDE)
    ids = [seq for seq, _ in inputs]
    ids.extend(ids[::48])
    groups, extra = d.conditions()[arm]
    prefix = [len(groups), extra, *groups, len(ids)]
    payload = (
        " ".join(map(str, prefix))
        + "\n"
        + "".join(" ".join(map(str, [len(seq), *seq])) + "\n" for seq in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(d.tr.a.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    raw, tmp, log = (
        dest.with_suffix(suffix) for suffix in (".raw", ".partial", ".log")
    )
    with log.open("wb") as err:
        subprocess.run(
            [EXE, *paths, raw, "4"],
            input=payload,
            text=True,
            env=env,
            stderr=err,
            check=True,
        )
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or paths != d.tr.s.verify(d.tr.s.WIDE)
    ):
        raise ValueError("Different parent")
    if arm != d.FULL:
        checked(d.FULL)
    reference = marker(d.FULL).with_suffix(".bin")
    with (
        raw.open("rb") as src,
        tmp.open("wb") as out,
        nullcontext(None) if arm == d.FULL else reference.open("rb") as base,
    ):
        scores = split(src, out, groups, base)
    tmp.replace(dest.with_suffix(".bin"))
    data = {"top": scores, "sha": checksum(dest.with_suffix(".bin"))}
    c.save(dest, config, data, lambda file: checked(arm, file))
    raw.unlink()
    print(
        "Verified",
        arm,
        "correct next tokens",
        sum(x == y for x, (_, y) in zip(scores, inputs, strict=True)),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield d.job()
    yield Work(
        "budget-independent-build",
        BUILD,
        ("python3", "dense_budget_intervene.py", "build"),
        (d.INPUTS,),
    )
    for arm in d.ARMS:
        needs = [BUILD]
        if arm != d.FULL:
            needs.append(marker(d.FULL))
        if arm == d.RESTORE:
            needs.extend(marker(k) for k in d.ARMS[1:-1])
        yield Work(
            "budget-independent-" + arm,
            marker(arm),
            (*d.tr.a.c.d.job().command[:-2], "dense_budget_intervene.py", arm),
            tuple(needs),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
