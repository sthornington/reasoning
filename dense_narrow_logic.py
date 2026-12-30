"""Measure original learning and guard prompts on the physically smaller export."""

import os
import subprocess
from time import monotonic

import dense_atoms as a
import layer_runtime
import rule_vote_project as widths
from binding_portable import checksum
from inquiry import write
from report_config import configuration
from skills_probe import digest
from width_study import read

ROOT = a.ROOT / "compact"
EXE = ROOT / "measure"
OBSERVED = ROOT / "observed.json"
TRACE = ROOT / "states.bin"
MODEL = widths.files("compact")[0]
HIDDEN = 3072
SIZE = 2324855808


def sources():
    head, body, code = a.sources()
    check = "(3244981248ULL-drop*109320192ULL)"
    if body.count(check) != 1 or code.count("int FF=8448;") != 1:
        raise ValueError("Native source changed")
    body = body.replace(check, f"{SIZE}ULL")
    code = code.replace("int FF=8448;", f"int FF={HIDDEN};")
    # The extra histories have already been tokenized with the frozen tokenizer.
    start = code.index("        int size;")
    stop = code.index("        auto eval=", start)
    code = (
        code[:start]
        + """        int size;
        require(bool(std::cin>>size) && size!=0 && size<65536 && size>=-512 &&
                std::cin.get()=='\\n',"Bad input");
        std::vector<int> seq(512);
        int len;
        if(size<0) {
            len=-size;
            for(int j=0;j<len;++j)
                require(bool(std::cin>>seq[j]) && seq[j]>=0 && seq[j]<Vocab,"Invalid id");
        } else {
            std::string s(size,' ');
            require(bool(std::cin.read(s.data(),size)),"Short input");
            len=llama_tokenize(vocab,s.data(),size,seq.data(),seq.size(),false,true);
            require(len>6 && len<=512 && seq[0]==1 && seq[1]==17 && seq[len-4]==34 &&
                    seq[len-3]==35 && seq[len-2]==6566 && seq[len-1]==1058,"Wrong template");
        }
        seq.resize(len);
"""
        + code[stop:]
    )
    return head, body, code


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("network_head.h", "network_body.h", "measure.cpp"), sources(), strict=True
    ):
        (ROOT / name).write_text(src)
    a.t.c.b.v.t.build(ROOT / "measure.cpp", EXE)


def history():
    return a.d.inputs()[:512]


@configuration
def config():
    parent = widths.parent(widths.SMALL)
    if (
        3244981248 - sum(8448 - v for v in parent["widths"]) * 3 * 3072 != SIZE
        or parent["widths"][-1] != HIDDEN
    ):
        raise ValueError("Unexpected physical shape")
    return {
        "source": digest(sources()),
        "exe": checksum(EXE),
        "libs": a.config()["libs"],
        "variable_width": layer_runtime.checked(),
        "model": parent["model"],
        "bytes": MODEL.stat().st_size,
        "parameters": SIZE,
        "training": digest(a.train()),
        "guard": digest(history()),
        "system": a.t.g.DIRECT,
        "labels": list(a.IDS),
    }


def environment():
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        str(layer_runtime.DEST) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    return env


def run(prompts, label, adapter=None, *, capture=False):
    guards = history() if capture else []
    n = len(guards) + len(prompts)
    payload = f"{n} {int(capture)}\n".encode()
    payload += b"".join(a.t.c.b.v.request((a.t.g.DIRECT, p)) for p in prompts)
    payload += "".join(
        f"{-len(q)}\n" + " ".join(map(str, q)) + "\n" for q in guards
    ).encode()
    tmp = ROOT / (label + ".partial")
    log = ROOT / (label + ".log")
    start = monotonic()
    with log.open("wb") as stream:
        response = subprocess.check_output(
            [EXE, MODEL, adapter or "none", tmp, "gpu"],
            input=payload,
            stderr=stream,
            env=environment(),
        )
    secs = monotonic() - start
    rows = a.decode(response, n)
    if (
        b"offloaded 27/27 layers to GPU" not in log.read_bytes()
        or tmp.stat().st_size != n * (3072 + HIDDEN) * 4 * int(capture)
        or (guards and [v[0] for v in rows[len(prompts) :]] != list(map(len, guards)))
    ):
        raise ValueError("Incomplete capture")
    if capture:
        tmp.replace(TRACE)
    else:
        tmp.unlink()
    return {"rows": rows, "seconds": secs, "prompts": digest(prompts)}


def checked(file=OBSERVED):
    doc = read(file)
    data = doc["data"]
    items = a.train()[1]
    if (
        doc["config"] != config()
        or doc["digest"] != digest(data)
        or len(data["rows"]) != len(items) + 512
        or len(items) != 315
        or data["prompts"] != digest(items)
        or checksum(TRACE) != data["trace"]
        or TRACE.stat().st_size != (len(items) + 512) * (3072 + HIDDEN) * 4
    ):
        raise ValueError("Invalid compact trace")
    return data


def capture():
    if OBSERVED.exists():
        checked()
        return
    build()
    cfg = config()
    if checksum(MODEL) != cfg["model"]:
        raise ValueError("Mismatched base")
    data = run(a.train()[1], "calibration", capture=True)
    data["trace"] = checksum(TRACE)
    if checksum(MODEL) != cfg["model"] or config() != cfg:
        raise ValueError("Changed calibration")
    tmp = OBSERVED.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(OBSERVED)
    print(
        "Verified 315 compact training states and 512 independent histories", flush=True
    )


def job():
    from campaign import Work

    return Work(
        "narrow-logic-states",
        OBSERVED,
        (*a.d.job().command[:-2], "dense_narrow_logic.py"),
        (a.DONE, a.d.FIT, widths.port.small.DONE),
    )


if __name__ == "__main__":
    capture()
