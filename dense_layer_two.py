"""Find which positions account for damage from a layer-two gate ablation."""

import io
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import dense_budget_intervene as n
from binding_portable import checksum
from skills_probe import digest
from width_study import read

d, c = n.d, n.c
ROOT = d.ROOT / "positions"
SRC, EXE, BUILD = ROOT / "probe.cpp", ROOT / "probe", ROOT / "build.json"
REF, RESET = "intact", "restore"
TESTS = {
    REF: (0, 0),
    "all": (0, 1),
    "first": (0, 2),
    "after": (0, 3),
    "second": (0, 4),
    "tail": (0, 5),
    "last": (0, 6),
    "control-all": (14, 1),
    "control-first": (14, 2),
    "control-after": (14, 3),
    RESET: (0, 0),
}
NORM = struct.Struct("<" + str(4 * n.WIDTH) + "d")
TAP = """
        if(tap.observed==3) {
            check(ggml_nelements(t)==8448*length_now,"Partial history");
            size_t size=ggml_nelements(t)*sizeof(float);
            std::vector<float> x(ggml_nelements(t));
            ggml_backend_tensor_get(t,x.data(),0,size);
            for(int pos=0;pos<length_now;++pos) {
                int region=pos<2?pos:(pos+1==length_now?3:2);
                auto *block = x.data()+pos*8448;
                if(record_power) for(int k=0;k<8448;++k) {
                    double v=block[k];
                    power[region*8448+k]+=v*v;
                }
                bool erase=selection==1 || (selection==2 && pos==0) ||
                           (selection==3 && pos>0) || (selection==4 && pos==1) ||
                           (selection==5 && pos>=2) || (selection==6 && pos+1==length_now);
                if(erase) std::fill_n(block+last_group*256,256,0.0f);
            }
            if(selection) {
                std::vector<float> checkback(x.size());
                ggml_backend_tensor_set(t,x.data(),0,size);
                ggml_backend_tensor_get(t,checkback.data(),0,size);
                check(!std::memcmp(x.data(),checkback.data(),size),"Intervention did not take");
            }
        }
"""


def code():
    text = n.code()
    start = text.index("        if(tap.observed==3 && last_group>=0)")
    end = text.index("        for(int i=0;i<8448;++i) check", start)
    text = text[:start] + TAP + text[end:]

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Unexpected source")
        text = text.replace(old, new)

    change(
        "static int last_group=-1;",
        """static int last_group=-1, length_now, selection;
static bool record_power;
static double power[4*8448]={};""",
    )
    change(
        "    int count;\n    check(bool(std::cin >> count)",
        """    int count, histories;
    check(bool(std::cin>>selection>>histories) && selection>=0 && selection<=6 &&
          histories>0 && last_group>=0 && groups==0,"Invalid intervention");
    check(bool(std::cin >> count)""",
    )
    change(
        "        state.count = 0;",
        """        length_now=n;
        record_power=j<histories;
        state.count = 0;""",
    )
    change(
        "    raw.close();",
        """    raw.write(reinterpret_cast<const char *>(power),sizeof(power));
    raw.close();""",
    )
    return text


def spec():
    return {
        "driver": checksum(Path(__file__)),
        "parent": n.spec(),
        "runtime": n.built(),
        "source": digest(code()),
        "panel": read(d.INPUTS)["digest"],
    }


def built(file=None):
    doc = c.load(file or BUILD, spec())
    if SRC.read_text() != code() or doc != {"exe": checksum(EXE)}:
        raise ValueError("Wrong executable")
    return doc


def build():
    if BUILD.exists():
        return built()
    if d.conditions()[d.ALT] != ([0], -1) or d.FOCUS != 14:
        raise ValueError("Invalid control")
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(code())
    d.tr.a.c.trace.v.runner.BUILD.build(SRC, EXE)
    c.save(BUILD, spec(), {"exe": checksum(EXE)}, built)


def marker(arm):
    if arm not in TESTS:
        raise ValueError("Unknown placement")
    return ROOT / (arm + ".json")


def cfg(arm):
    return {
        "arm": arm,
        "mask": list(TESTS[arm]),
        "build": built(),
        "setup": spec(),
        "wide": read(n.marker(d.RESTORE))["digest"],
        "parent": d.tr.s.files(d.tr.s.WIDE)[1],
    }


def energies(blob):
    x = NORM.unpack(blob)
    if not all(math.isfinite(v) and v >= 0 for v in x):
        raise ValueError("Nonfinite activation")
    return [x[i * n.WIDTH : (i + 1) * n.WIDTH] for i in range(4)]


def checked(arm, file=None):
    data = c.load(file or marker(arm), cfg(arm))
    if (
        data["energy"] != checksum(ROOT / "energy.bin")
        or len(data["top"]) != d.N
        or any(type(t) is not int or not 0 <= t < 131072 for t in data["top"])
    ):
        raise ValueError("Invalid observations")
    reference = {
        REF: d.FULL,
        RESET: d.RESTORE,
        "all": d.ALT,
        "control-all": d.SINGLE,
    }.get(arm)
    if reference and data["top"] != n.checked(reference)["top"]:
        raise ValueError("Activation and gate removal disagree")
    if arm != REF and data["energy"] != checked(REF)["energy"]:
        raise ValueError("Different incoming states")
    return data


def run(arm):
    dst = marker(arm)
    if dst.is_file():
        return checked(arm)
    config = cfg(arm)
    panel = d.checked()
    group, mode = TESTS[arm]
    paths = d.tr.s.verify(d.tr.s.WIDE)
    ids = [x for x, _ in panel]
    ids.extend(ids[::48])
    prefix = [0, group, mode, d.N, len(ids)]
    payload = (
        " ".join(map(str, prefix))
        + "\n"
        + "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in ids)
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(d.tr.a.c.trace.v.layer_runtime.DEST)
        + os.pathsep
        + env.get("LD_LIBRARY_PATH", "")
    )
    log = dst.with_suffix(".log")
    raw = dst.with_suffix(".raw")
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
        raise ValueError("Wrong parent")
    n.checked(d.FULL)
    count = (n.STRIDE + 4) * len(ids)
    with raw.open("rb") as src, n.marker(d.FULL).with_suffix(".bin").open("rb") as base:
        top = n.split(io.BytesIO(src.read(count)), io.BytesIO(), [], base)
        blob = src.read()
    energies(blob)
    path = ROOT / "energy.bin"
    if arm == REF:
        path.write_bytes(blob)
    if path.read_bytes() != blob:
        raise ValueError("Changed pre-intervention energy")
    data = {"top": top, "energy": checksum(path)}
    c.save(dst, config, data, lambda file: checked(arm, file))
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
        "layer-two-build", BUILD, ("python3", "dense_layer_two.py", "build"), (n.BUILD,)
    )
    for name in TESTS:
        needs = [BUILD, n.marker(d.RESTORE)]
        if name != REF:
            needs.append(marker(REF))
        if name == RESET:
            needs.extend(marker(k) for k in TESTS if k not in (REF, RESET))
        yield Work(
            "layer-two-" + name,
            marker(name),
            (*d.tr.a.c.d.job().command[:-2], "dense_layer_two.py", name),
            tuple(needs),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
