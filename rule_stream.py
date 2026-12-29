"""Independent local inference with a projected attention signal from the input."""

import math
import struct
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import rule_stream_pack as pack
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r, new, root = pack.r, pack.new, pack.ROOT
CPP = Path("rule_stream.cpp")
EXE = root / "run"
ARMS = ("empty", "now", "after", "gate", "double", "early-double", "reverse")
PANELS = {"Fifth": r.PANELS["Fifth"], "Seventh": new}


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unverified panel")
    return root / (panel + ".json")


def job(panel):
    from campaign import Work

    deps = [pack.DONE, PANELS[panel].INPUTS]
    if panel == "Seventh":
        deps.append(marker("Fifth"))
    return Work(
        "rule-stream-" + panel.lower(),
        marker(panel),
        (*r.job("Fifth").command[:-2], "rule_stream.py", panel),
        tuple(deps),
    )


def sources():
    short, long, driver = r.sources()

    def replace(old, new):
        nonlocal driver
        if driver.count(old) != 1:
            raise ValueError("Unknown decoding source")
        driver = driver.replace(old, new)

    replace("struct Swap {", CPP.read_text() + "\nstruct Swap {")
    replace(
        "    if(!s.armed) return !ask;",
        """    if(stream.remaining) return stream.read(t,ask);
    if(!s.armed) return !ask;""",
    )
    replace("require(argc==3,", "require(argc==5,")
    replace(
        "    Gain gain(model,ctx);",
        """    Gain gain(model,ctx);
    stream.load(argv[3],gain);
    std::ofstream check(argv[4],std::ios::binary|std::ios::trunc);
    require(bool(check),"Could not save diagnostic");""",
    )
    replace(
        "        State empty, after;",
        """        State empty, after;
        stream.collect(gain,batch,size,prompts);
        check.write(reinterpret_cast<const char*>(stream.scores.data()),sizeof(stream.scores));
        require(bool(check),"Invalid stream write");
        auto open=Clock::now();""",
    )
    replace(
        '        sample("empty",&empty,nullptr,0);',
        """        auto fast=sample("empty",&empty,nullptr,0);
        auto live=stream.apply(empty,20);
        auto ready=Clock::now();
        sample("now",nullptr,&live,2);
        auto done=Clock::now();
        require(fast==answer(gain,batch,size,info,0),"Immediate rollback failed");
        auto start_work=Clock::now();""",
    )
    replace(
        "        auto normal=answer(gain,batch,size,info,0);",
        """        auto finish_work=Clock::now();
        auto normal=answer(gain,batch,size,info,0);
        auto ordinary=Clock::now();""",
    )
    left = driver.index('        sample("gate",')
    right = driver.index("        require(normal==answer(", left)
    driver = (
        driver[:left]
        + """        sample("gate",nullptr,&empty,1);
        sample("double",nullptr,&live,2);
        auto on=Clock::now();
        sample("early-double",nullptr,&live,3);
        auto off=Clock::now();
        auto reverse=stream.apply(empty,-20);
        sample("reverse",nullptr,&reverse,3);
        std::cout<<"TIME";
        for(auto d:{ready-open,done-ready,finish_work-start_work,ordinary-finish_work,off-on})
            std::cout<<' '<<std::chrono::duration<double>(d).count();
        std::cout<<std::endl;
"""
        + driver[right:]
    )
    return short, long, driver


def build():
    root.mkdir(parents=True, exist_ok=True)
    for name, src in zip(
        ("timed_rows.cpp", "timed_deliberation.cpp", CPP.name), sources(), strict=True
    ):
        (root / name).write_text(src)
    r.test.t.build(root / CPP.name, EXE)


def config(panel):
    marker(panel)
    bench = PANELS[panel]
    info = pack.config()
    file = pack.checked()
    inputs = r.b.g.panel_prompts(bench)
    examples = [
        (v[:-3], q.answer, r.model.NAMES[ids[0]])
        for (_, v, ids), q in zip(inputs, bench.questions(), strict=True)
    ]
    cfg = {
        "model": info["model"],
        "adapter": file["sha256"],
        "rows": info["rows"],
        "near": r.b.g.nearby(info["rows"]),
        "version": 1,
        "panel": panel,
        "inputs": digest(examples),
        "source": digest(sources()),
        "arms": list(ARMS),
        "libs": [
            checksum(r.test.t.BIN / name)
            for name in (
                "libllama.so",
                "libggml.so",
                "libggml-base.so",
                "libggml-cuda.so",
            )
        ],
    }
    if any(seq[-1] != 34 or len(seq) > 256 for seq, _, _ in examples):
        raise ValueError("Invalid prompt")
    return cfg, examples


def parse(text, examples):
    timing = []
    normal = []
    for line in text.splitlines():
        if line.startswith("READ "):
            timing.append([float(line.split()[1])])
        elif line.startswith("TIME "):
            timing[-1].extend(map(float, line.split()[1:]))
        else:
            normal.append(line)
    if len(timing) != 6 or any(
        len(row) != 6 or not all(0 < x < math.inf for x in row) for row in timing
    ):
        raise ValueError("Missing batch timings")
    return {
        **r.parse("\n".join(normal), examples, ARMS),
        "timings": [sum(v) for v in zip(*timing, strict=True)],
    }


def signals(panel, source):
    raw = source.read_bytes()
    if len(raw) != 144 * 12 * 4:
        raise ValueError("Bad score count")
    live = struct.unpack("<1728f", raw)
    if not all(map(math.isfinite, live)):
        raise ValueError("Invalid readout")
    if panel != "Fifth":
        return None
    with ZipFile(pack.fit.path(5)) as z:
        predicted = pack.trial.matrix(z.read("heads.npy"))
    return max(
        abs(x - y)
        for x, y in zip(live, (v for row in predicted for v in row), strict=True)
    )


def validate(panel, d):
    r.validate(d, arms=ARMS)
    if len(d["timings"]) != 6 or not all(0 < x < math.inf for x in d["timings"]):
        raise ValueError("Bad timing record")
    if panel == "Fifth":
        ref = read(pack.trial.DONE)
        if digest(ref["data"]) != ref["digest"]:
            raise ValueError("Bad reference")
        z = ref["data"]
        if (
            d["work"] != z["work"]
            or d["states"] != z["states"]
            or any(
                d["results"][k] != z["results"][k]
                for k in ("empty", "after", "double", "early-double")
            )
            or not 0 <= d["error"] < 0.001
        ):
            raise ValueError("Deployment disagrees with the saved swap")
    elif panel != "Seventh" or d["error"] is not None:
        raise ValueError("Held-out examples cannot use prior scores")


def checked(panel):
    doc = read(marker(panel))
    if doc["config"] != config(panel)[0] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Invalid streaming run")
    validate(panel, doc["data"])
    return doc["data"]


def run(panel):
    cfg, examples = config(panel)
    path = r.model.path("project")
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong deployment")
    if panel == "Seventh":
        checked("Fifth")
    build()
    out = marker(panel)
    log = out.with_suffix(".log")
    tmp = out.with_suffix(".partial")
    record = out.with_suffix(".signal")
    with log.open("wb") as handle:
        start = time.monotonic()
        p = subprocess.run(
            [str(EXE), str(path), str(tmp), str(pack.PATH), str(record)],
            input=r.payload(cfg, examples),
            stdout=subprocess.PIPE,
            stderr=handle,
            check=True,
        )
        elapsed = time.monotonic() - start
    d = parse(p.stdout.decode("ascii"), examples)
    d.update(
        seconds=elapsed,
        states=checksum(tmp),
        error=signals(panel, record),
        buffers=r.test.d.budgets(
            log.read_text(errors="replace"), r.test.d.t.m.BASE, adapter=False
        ),
    )
    print(
        panel,
        "error",
        d["error"],
        "pairs",
        {
            k: len(pack.fit.probe.trace.PAIRS(a["scores"]))
            for k, a in d["results"].items()
        },
        flush=True,
    )
    validate(panel, d)
    if checksum(path) != cfg["model"] or cfg != config(panel)[0]:
        raise ValueError("Changed deployment")
    tmp.unlink()
    record.unlink()
    write(out, {"config": cfg, "data": d, "digest": digest(d)})
    checked(panel)
    print("Verified", panel)


if __name__ == "__main__":
    run(sys.argv[1])
